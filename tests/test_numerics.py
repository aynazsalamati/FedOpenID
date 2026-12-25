import numpy as np
import pytest

from fedopenid.aggregation import ABLATIONS, aggregation_weights, aggregation_weights_masked, clip_factor, consistency
from fedopenid.allocation import AllocationError, label_independent_assignment, repair_min_support
from fedopenid.drift import moment_shift_score
from fedopenid.model import fit, forward, init_params
from fedopenid.scoring import PrototypeUnavailable, aggregate_statistics, calibrate_threshold, client_statistics
from fedopenid.simulation import SimConfig


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_weights_sum_to_one_and_floor(ablation):
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(1, 500, 6); r = rng.random(6); q = .1 + .9 * rng.random(6); xi = rng.random()
        w, pi = aggregation_weights(n, r, q, ablation, xi=xi, exponent=rng.uniform(0, 4))
        assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
        if ablation not in ("fedavg", "sample-count"):
            assert (w >= xi * pi - 1e-15).all()
        mask = rng.random(6) < .6; mask[0] = True
        wm, _ = aggregation_weights_masked(n, r, q, mask, ablation, xi=xi)
        ws, _ = aggregation_weights(n[mask], r[mask], q[mask], ablation, xi=xi)
        assert np.allclose(wm[mask], ws, atol=1e-14) and (wm[~mask] == 0).all()


def test_weight_validation():
    with pytest.raises(ValueError):
        aggregation_weights([1, 2], [1, 1], [1, 1], xi=1.5)
    with pytest.raises(ValueError):
        aggregation_weights([0, 2], [1, 1], [1, 1])
    with pytest.raises(ValueError):
        aggregation_weights_masked([1, 2], [1, 1], [1, 1], [False, False])


def test_clipping_bound_and_consistency_range():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=20)
    for _ in range(100):
        dv = rng.normal(size=20) * rng.uniform(0, 10)
        q, norm = consistency(dv, ref, .1)
        assert .1 - 1e-12 <= q <= 1 + 1e-12
        assert np.linalg.norm(dv * clip_factor(norm, "full")) <= 1 + 1e-9
    assert consistency(np.zeros(3), ref[:3])[0] == 1.0


def test_threshold_rule_rejects_at_most_rho_on_calibration():
    rng = np.random.default_rng(2)
    for M in (1, 2, 19, 20, 101, 1000):
        s = rng.random(M)
        for rho in (.01, .05, .2, .5):
            tau = calibrate_threshold(s, rho)
            assert (s > tau).mean() <= rho + 1e-12
    with pytest.raises(ValueError):
        calibrate_threshold([], .05)
    with pytest.raises(FloatingPointError):
        calibrate_threshold([0.1, np.nan], .05)
    with pytest.raises(ValueError):
        calibrate_threshold([0.1], 1.0)


def test_prototypes_unavailable_and_nonfinite():
    h = np.ones((4, 3)); y = np.array([0, 0, 1, 1])
    with pytest.raises(PrototypeUnavailable):
        aggregate_statistics([client_statistics(h, y, 3)])
    with pytest.raises(ValueError):
        client_statistics(np.array([[np.nan, 1, 1]]), np.array([0]), 2)
    with pytest.raises(ValueError):
        client_statistics(h, np.array([0, 0, 1, -1]), 2)


@pytest.mark.parametrize("hidden,scheme", [((7,), "legacy"), ((6, 5), "he")])
def test_gradient_matches_finite_differences(hidden, scheme):
    """One full-batch, unweighted step equals -lr * (finite-difference gradient + wd*theta)."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(9, 4)); y = rng.integers(0, 3, 9)
    p = init_params(rng, 4, hidden, 3, scheme)

    class Fixed:  # rng stub: choice returns 0..n-1 so the batch is the full data set exactly once
        def choice(self, n, size, replace, p):
            return np.arange(n)
    lr, wd = 1e-3, 0.0
    new = fit(p, x, y, np.zeros(9), 0, 1, lr, Fixed(), batch=9, weight_decay=wd)
    grad = [(v - u) / lr for v, u in zip(p, new)]

    def loss(params):
        prob = forward(params, x)[1]
        return -np.log(prob[np.arange(9), y]).mean()
    eps = 1e-6
    for i, v in enumerate(p):
        flat = v.ravel()
        for j in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            q = [w.copy() for w in p]; q[i].ravel()[j] += eps; lp = loss(q)
            q[i].ravel()[j] -= 2 * eps; lm = loss(q)
            assert abs((lp - lm) / (2 * eps) - grad[i].ravel()[j]) < 1e-5


def test_fit_refuses_unknown_labels_and_empty_buffer():
    rng = np.random.default_rng(4); p = init_params(rng, 3, (4,), 2)
    with pytest.raises(ValueError):
        fit(p, np.zeros((2, 3)), np.array([0, -1]), np.zeros(2), 0, 1, .1, rng)
    with pytest.raises(ValueError):
        fit(p, np.zeros((0, 3)), np.array([], dtype=int), np.zeros(0), 0, 1, .1, rng)


def test_drift_needs_two_samples():
    with pytest.raises(ValueError):
        moment_shift_score(np.zeros((1, 3)), np.zeros((5, 3)))


def test_repair_terminates_when_infeasible():
    import pandas as pd
    data = pd.DataFrame({"_split": ["train"] * 30, "_family": ["Benign"] * 30})
    client = np.zeros(30, dtype=int)
    with pytest.raises(AllocationError):
        repair_min_support(data, client.copy(), 4, 20, "random_donor", np.random.default_rng(0))
    out = repair_min_support(data, client.copy(), 2, 10, "random_donor", np.random.default_rng(0))
    assert np.bincount(out, minlength=2).min() >= 10


def test_label_independent_assignment():
    keys = [f"f:{i}" for i in range(1000)]
    a = label_independent_assignment(keys, 4, 7); b = label_independent_assignment(keys, 4, 7)
    assert (a == b).all() and set(a) == {0, 1, 2, 3}


@pytest.mark.parametrize("kw", [dict(xi=1.2), dict(participation=0), dict(participation=1.1), dict(noise_rate=2), dict(noise_clients=9),
                                dict(alpha=0), dict(quantity_skew=-1), dict(dropout=1), dict(exponent=-1), dict(rho=0), dict(rounds=0),
                                dict(reference="central", ablation="fedavg"), dict(reference="local", score_mode="prototype"),
                                dict(update_scale=float("nan")), dict(init="legacy", hidden=(4, 4))])
def test_invalid_configurations_rejected(kw):
    with pytest.raises(ValueError):
        SimConfig(**kw).validate()
