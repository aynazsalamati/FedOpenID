"""Phase III-A: V2 candidate modules (independently switchable; defaults = V1) and W-2 regression tests."""
import numpy as np
import pytest

from conftest import SCHEMA
from fedopenid.data.ciciot2023 import DEV_ROLES, load_manifest_rows
from fedopenid.model import fit, init_params, sampling_weights
from fedopenid.schema import LabelMapping
from fedopenid.simulation import SimConfig, geometric_median, run_simulation


# ---------------------------------------------------------------- unit level
def test_class_preserving_recency_keeps_class_mass():
    y = np.array([0] * 50 + [1] * 50); age = np.r_[np.full(50, 8.), np.zeros(50)]  # class 0 is old
    v1 = sampling_weights(y, age, 1, True); v2 = sampling_weights(y, age, 1, True, class_preserving=True)
    assert v1[y == 0].sum() < 0.5 - 1e-3                      # V1: recency moves mass away from the old class
    assert np.isclose(v2[y == 0].sum(), .5) and np.isclose(v2.sum(), 1)
    v3 = sampling_weights(y[:70], age[:70], 1, False, class_preserving=True)
    assert np.isclose(v3[y[:70] == 0].sum(), 50 / 70)         # without class balance: empirical class share kept


def test_class_preserving_orders_within_class():
    y = np.zeros(10, int); age = np.arange(10.)
    w = sampling_weights(y, age, 1, True, class_preserving=True)
    assert np.all(np.diff(w) < 0)


def test_prox_zero_is_identical_and_prox_pulls_to_anchor():
    rng0 = np.random.default_rng(0); x = rng0.normal(size=(200, 5)); y = rng0.integers(0, 3, 200)
    p = init_params(np.random.default_rng(1), 5, (8,), 3, "legacy")
    a = fit(p, x, y, np.zeros(200), 0, 30, .1, np.random.default_rng(2))
    b = fit(p, x, y, np.zeros(200), 0, 30, .1, np.random.default_rng(2), prox_mu=0.)
    c = fit(p, x, y, np.zeros(200), 0, 30, .1, np.random.default_rng(2), prox_mu=5.)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    dist = lambda m: sum(np.linalg.norm(u - v) for u, v in zip(m, p))
    assert dist(c) < dist(a)


def test_geometric_median_robust_to_outlier():
    V = np.r_[np.ones((4, 3)), [[-100., -100., -100.]]]
    assert np.allclose(geometric_median(V), 1, atol=1e-3)
    assert np.allclose(geometric_median(np.zeros((3, 4))), 0)  # zero updates


# ---------------------------------------------------------------- engine level (synthetic CICIoT-like fixture)
def _run(data, **kw):
    cfg = dict(clients=4, rounds=5, steps=10, seed=3, evaluation="development", scenario="noniid_drift",
               class_balance=True, score_mode="softmax", allocation="dirichlet", repair="random_donor")
    cfg.update(kw)
    return run_simulation(data, SCHEMA.features, SimConfig(**cfg), log=lambda m: None)


@pytest.fixture(scope="module")
def dev(synthetic_ciciot):
    return load_manifest_rows(*synthetic_ciciot, SCHEMA, LabelMapping.load(), roles=DEV_ROLES)


def test_v2_defaults_are_v1(dev):
    a = _run(dev); b = _run(dev, clip_mode="fixed", reference_mode="ema_aggregate", quality_mode="ema_r0", shift_mode="v1", prox_mu=0.)
    assert all(np.array_equal(u, v) for u, v in zip(a["params"], b["params"]))


def _gap(dev, seeds, **kw):
    out = []
    for sd in seeds:
        d = _run(dev, seed=sd, update_scale=-3.0, **kw)["weight_diagnostics"]; late = d[d["round"] >= 1]
        out.append(late[late.client == 0]["consistency"].mean() - late[late.client != 0]["consistency"].mean())
    return np.array(out)


def test_W2_median_clip_reduces_capture_on_average(dev):
    """W-2 regression: median clipping lowers the reversed client's consistency relative to honest clients."""
    assert _gap(dev, range(4, 8), clip_mode="median").mean() < 0
    d = _run(dev, seed=4, update_scale=-3.0, clip_mode="median")["weight_diagnostics"]
    assert (d.loc[d.client == 0, "update_norm_after_clip"] <= d.loc[d.client == 0, "clip_radius_median"] * (1 + 1e-9)).all()


@pytest.mark.xfail(strict=True, reason="PHASE III FINDING: adaptive median clipping ALONE does not prevent reference capture in every "
                   "seed when honest updates are near-orthogonal (synthetic fixture, seed 3); a robust reference is also needed.")
def test_W2_median_clip_alone_prevents_capture_every_seed(dev):
    assert (_gap(dev, [3], clip_mode="median") < 0).all()


@pytest.mark.parametrize("ref", ["geomedian_ema", "coordmedian_ema"])
def test_W2_robust_reference_prevents_capture(dev, ref):
    d = _run(dev, update_scale=-3.0, reference_mode=ref)["weight_diagnostics"]; late = d[d["round"] >= 1]
    assert late[late.client == 0]["consistency"].mean() < late[late.client != 0]["consistency"].mean()


def test_W2_v1_still_captured(dev):
    """The V1 limitation is preserved explicitly (V1 must not be silently changed)."""
    d = _run(dev, update_scale=-3.0)["weight_diagnostics"]; late = d[d["round"] >= 1]
    assert late[late.client == 0]["consistency"].mean() > late[late.client != 0]["consistency"].mean()


def test_median_clip_zero_and_small_population(dev):
    # 2 of 4 clients per round: median of two norms; must run and keep weights valid
    r = _run(dev, clip_mode="median", participation=.5)
    ws = r["rounds"].groupby("round")["weight"].sum()
    assert np.allclose(ws[ws > 0], 1)


def test_bias_corrected_quality_starts_at_first_observation(dev):
    d = _run(dev, quality_mode="bias_corrected")["weight_diagnostics"]
    first = d[d["round"] == 0]
    assert np.allclose(first["quality_ema"], first["local_val_macro_f1_raw"])


# ---------------------------------------------------------------- Phase III-B: final V2 (shift off), attackers, robust aggregators
from fedopenid.simulation import V2_PRIMARY, robust_aggregate


def _same(a, b):
    return all(np.array_equal(u, v) for u, v in zip(a["params"], b["params"]))


def test_shift_off_equals_v1_no_shift_ablation(dev):
    assert _same(_run(dev, shift_mode="off"), _run(dev, ablation="no-shift"))
    assert not _same(_run(dev, shift_mode="off"), _run(dev))  # the alarm does act in this scenario


def test_new_defaults_are_v1(dev):
    assert _same(_run(dev), _run(dev, attack_clients=1, aggregator="mean"))
    assert _same(_run(dev, update_scale=-3.), _run(dev, update_scale=-3., attack_clients=1, aggregator="mean"))


def test_v2_primary_runs_and_resists_capture(dev):
    d = _run(dev, update_scale=-3.0, **V2_PRIMARY)["weight_diagnostics"]; late = d[d["round"] >= 1]
    assert late[late.client == 0]["consistency"].mean() < late[late.client != 0]["consistency"].mean()


def test_attack_clients_marks_affected(dev):
    r = _run(dev, update_scale=-3.0, attack_clients=2)["rounds"]
    assert set(r.loc[r.affected, "client"]) == {0, 1}


class _A:
    trim_beta = .25
    def __init__(self, g): self.aggregator = g


@pytest.mark.parametrize("agg", ["coord_median", "trimmed_mean", "geomedian", "centered_clip"])
def test_robust_aggregators_bound_single_outlier(agg):
    p = [np.zeros((2, 2)), np.zeros(3)]
    ups = [[np.ones((2, 2)), np.ones(3)] for _ in range(4)] + [[np.full((2, 2), -1e3), np.full(3, -1e3)]]
    g, st = robust_aggregate(_A(agg), ups, np.zeros(7), p)
    gv = np.r_[g[0].ravel(), g[1]]
    assert np.abs(gv).max() < 2 and gv.mean() > 0 and np.allclose(st, gv)


@pytest.mark.parametrize("agg", ["coord_median", "trimmed_mean", "geomedian", "centered_clip"])
def test_robust_aggregator_engine_runs(dev, agg):
    r = _run(dev, update_scale=-3.0, aggregator=agg)
    assert all(np.isfinite(v).all() for v in r["params"])
