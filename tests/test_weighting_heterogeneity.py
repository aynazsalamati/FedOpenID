"""Phase II 2A: every adaptive-weighting component, exercised with deliberately heterogeneous clients.

Each test isolates one component and states the expected direction. Nothing here tunes weights; the tests
only check the implemented rule  w = (1-xi) * pi*((eps+r)q)^nu / sum(...) + xi * pi.
"""
import numpy as np
import pytest

from conftest import SCHEMA
from fedopenid.aggregation import aggregation_weights_masked, clip_factor, consistency
from fedopenid.data.ciciot2023 import DEV_ROLES, load_manifest_rows
from fedopenid.diagnostics import round_weight_summary, total_variation, weight_counterfactuals
from fedopenid.drift import moment_shift_score
from fedopenid.model import sampling_weights
from fedopenid.schema import LabelMapping
from fedopenid.simulation import SimConfig, run_simulation

ALL = np.ones(2, dtype=bool)


def w(rule, n, q, c, xi=.2, nu=1.):
    return aggregation_weights_masked(np.array(n, float), np.array(q, float), np.array(c, float), ALL, rule, xi, nu)[0]


def test_quality_component_moves_weight_to_better_client():
    n, q, c = [100, 100], [.9, .3], [1, 1]
    full = w("full", n, q, c)
    assert full[0] > full[1]
    # exact value of the rule
    a = np.array([.5 * (1e-6 + .9), .5 * (1e-6 + .3)])
    assert np.allclose(full, .8 * a / a.sum() + .2 * .5, atol=1e-15)
    assert np.allclose(w("no-quality", n, q, c), [.5, .5])
    assert np.allclose(w("sample-count", n, q, c), [.5, .5])


def test_consistency_component_downweights_opposing_update():
    ref = np.array([1., 0., 0.])
    q_same, _ = consistency(np.array([2., 0., 0.]), ref)
    q_opp, _ = consistency(np.array([-2., 0., 0.]), ref)
    q_orth, _ = consistency(np.array([0., 2., 0.]), ref)
    assert q_same == 1.0 and q_opp == pytest.approx(.1) and q_orth == pytest.approx(.55)
    full = w("full", [100, 100], [.8, .8], [q_same, q_opp])
    assert full[0] > full[1]
    assert np.allclose(w("no-consistency", [100, 100], [.8, .8], [q_same, q_opp]), [.5, .5])


def test_consistency_is_neutral_without_reference():
    # round 0: the moving reference is zero, so every client gets q = 1 (component inactive by definition)
    assert consistency(np.array([1., 2.]), np.zeros(2))[0] == 1.0


def test_sample_count_factor():
    assert np.allclose(w("sample-count", [100, 300], [.5, .9], [1, .2]), [.25, .75])
    assert np.allclose(w("full", [100, 300], [.7, .7], [.9, .9]), [.25, .75])   # homogeneous r, q -> pi


def test_xi_floor_and_normalisation():
    full = w("full", [100, 100], [0.0, 1.0], [.1, 1.0])
    assert full.sum() == pytest.approx(1) and (full >= .2 * .5 - 1e-15).all()


def test_tv_identity_explains_equivalence():
    # TV(w, pi) = (1 - xi) * TV(a / sum a, pi): heterogeneity in (eps + r) q is shrunk by (1 - xi)
    n, q, c = np.array([100., 300., 200.]), np.array([.9, .6, .75]), np.array([.95, .8, 1.])
    m = np.ones(3, dtype=bool)
    full = aggregation_weights_masked(n, q, c, m, "full", .2, 1.)[0]
    pi = n / n.sum(); a = pi * (1e-6 + q) * c; a /= a.sum()
    assert total_variation(full, pi) == pytest.approx(.8 * total_variation(a, pi), rel=1e-12)


def test_quality_ema_starts_saturated():
    # r_{-1} = 1, beta_r = 0.2: after t rounds the initial value keeps weight 0.8^t, so clients that differ
    # strongly in raw F1 differ only mildly in r early in training (documented mechanism, not a bug)
    r = np.array([1., 1.]); f1 = np.array([.9, .1])
    for _ in range(2):
        r = .8 * r + .2 * f1
    assert r[0] - r[1] == pytest.approx(.8 * (1 - .8 ** 2))   # 0.288 instead of 0.8
    full = w("full", [100, 100], r, [1, 1])
    assert full[0] > full[1] and total_variation(full, [.5, .5]) < .2


def test_clipping_caps_norm_except_fedavg():
    assert clip_factor(5.0, "full") == pytest.approx(.2) and clip_factor(.5, "full") == 1
    assert clip_factor(5.0, "fedavg") == 1


def test_aggregate_moves_toward_preferred_client():
    e1, e2 = np.eye(2)
    upd = {0: [e1], 1: [e2]}
    n, q, c = np.array([100., 100.]), np.array([.9, .3]), np.array([1., 1.])
    cf = weight_counterfactuals(n, q, c, ALL, .2, 1.)
    s = round_weight_summary(0, [0, 1], cf["full"], cf, upd, upd, "full")
    g_full = cf["full"][0] * e1 + cf["full"][1] * e2
    assert g_full[0] > g_full[1]
    assert s["tv_applied_vs_sample-count"] > 0 and s["rel_aggregate_diff_vs_sample-count"] > 0
    assert s["tv_applied_vs_full"] == 0


def test_recency_and_shift_alarm():
    age = np.array([10., 5., 0.]); y = np.array([0, 0, 0])
    calm = sampling_weights(y, age, 0, False); alarm = sampling_weights(y, age, 1, False)
    assert calm[2] > calm[0] and alarm[2] / alarm[0] > calm[2] / calm[0]       # alarm forgets faster
    bal = sampling_weights(np.array([0, 0, 0, 1]), np.zeros(4), 0, True)
    assert bal[3] == pytest.approx(.5)                                           # class balancing


def test_drift_score_detects_shift():
    rng = np.random.default_rng(0); a = rng.normal(size=(200, 5))
    assert moment_shift_score(a, rng.normal(size=(200, 5))) < moment_shift_score(a, rng.normal(2, 1, size=(200, 5)))


# ---- engine level: heterogeneous clients built from deliberately corrupted synthetic data ----

def _run(data, **kw):
    cfg = dict(clients=4, rounds=5, steps=10, seed=3, evaluation="development", scenario="noniid_drift",
               class_balance=True, score_mode="softmax", allocation="dirichlet", repair="random_donor")
    cfg.update(kw)
    return run_simulation(data, SCHEMA.features, SimConfig(**cfg), log=lambda m: None)


@pytest.fixture(scope="module")
def dev(synthetic_ciciot):
    return load_manifest_rows(*synthetic_ciciot, SCHEMA, LabelMapping.load(), roles=DEV_ROLES)


def test_engine_downweights_label_noise_client(dev):
    res = _run(dev, noise_clients=1, noise_rate=.9)
    d = res["weight_diagnostics"]; late = d[d["round"] >= 2]
    noisy, clean = late[late.client == 0], late[late.client != 0]
    assert noisy["quality_ema"].mean() < clean["quality_ema"].mean()
    assert (noisy["weight_applied"] < noisy["weight_if_sample-count"]).all()


def test_engine_downweights_small_sign_reversed_client(dev):
    # opposing update of SMALLER norm than honest clients: consistency works as intended
    res = _run(dev, update_scale=-0.3)
    d = res["weight_diagnostics"]; late = d[d["round"] >= 1]
    bad, good = late[late.client == 0], late[late.client != 0]
    assert bad["consistency"].mean() < good["consistency"].mean()
    assert (bad["weight_applied"] < bad["weight_if_no-consistency"]).all()


@pytest.mark.xfail(strict=True, reason="KNOWN LIMITATION (Phase II finding W-2): a sign-reversed client whose update norm "
                   "exceeds the honest clients' dominates the aggregate; the consistency reference m_t is the moving "
                   "average of that aggregate, so the attacker becomes 'consistent' and honest clients are penalised. "
                   "Clipping (R=1) does not intervene because all update norms are < 1.")
def test_engine_downweights_large_sign_reversed_client(dev):
    res = _run(dev, update_scale=-3.0)
    d = res["weight_diagnostics"]; late = d[d["round"] >= 1]
    bad, good = late[late.client == 0], late[late.client != 0]
    assert bad["consistency"].mean() < good["consistency"].mean()


def test_large_sign_reversed_client_captures_reference_mechanism(dev):
    res = _run(dev, update_scale=-3.0)
    d = res["weight_diagnostics"]; late = d[d["round"] >= 1]
    assert (d["clip_factor"] == 1).all()                                   # R = 1 never binds
    norms = late.groupby("client")["update_norm_before_clip"].mean()
    cos = late.groupby("client")["cosine_to_reference"].mean()
    assert norms.idxmax() == 0 and cos.idxmax() == 0                       # largest update defines the reference
