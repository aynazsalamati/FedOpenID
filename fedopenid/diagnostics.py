"""Logging-only diagnostics for aggregation weights and training convergence (Phase II preflight).

Nothing here draws random numbers or modifies parameters, updates or weights: every function is a pure
read of quantities the engine already computed, so enabling diagnostics cannot change any training result
(verified by scripts/legacy_equivalence.py and the golden tests).
"""
from __future__ import annotations

import numpy as np

from .aggregation import aggregation_weights_masked
from .model import activations, flatten, forward

COUNTERFACTUAL_RULES = ("full", "no-quality", "no-consistency", "sample-count")


def cross_entropy(p, x, y):
    prob = forward(p, x)[1]
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-300, None))))


def full_gradient_norm(p, x, y):
    """L2 norm of the gradient of the mean cross-entropy (no weight decay) over all rows given."""
    hs = activations(p, x); h = hs[-1]; L = (len(p) - 2) // 2
    z = h @ p[-2] + p[-1]; z = z - z.max(axis=1, keepdims=True); e = np.exp(z); prob = e / e.sum(axis=1, keepdims=True)
    prob[np.arange(len(y)), y] -= 1; prob /= len(y)
    grads = [None] * len(p); grads[-2] = h.T @ prob; grads[-1] = prob.sum(0); delta = prob
    for layer in range(L - 1, -1, -1):
        dh = (delta @ p[2 * layer + 2].T) * (hs[layer] > 0)
        inp = x if layer == 0 else hs[layer - 1]
        grads[2 * layer] = inp.T @ dh; grads[2 * layer + 1] = dh.sum(0); delta = dh
    return float(np.linalg.norm(flatten(grads)))


def recency_stats(ages, lam):
    """Recency factors v_i = exp(-lambda * age_i) of the verified buffer (before any class balancing)."""
    if len(ages) == 0:
        return dict(recency_lambda=lam, recency_mean=None, recency_min=None, recency_ess_fraction=None)
    v = np.exp(-lam * np.asarray(ages, dtype=float))
    return dict(recency_lambda=float(lam), recency_mean=float(v.mean()), recency_min=float(v.min()),
                recency_ess_fraction=float(v.sum() ** 2 / (v ** 2).sum() / len(v)))


def raw_cosine(dv, reference, eps=1e-12):
    n, r = np.linalg.norm(dv), np.linalg.norm(reference)
    return None if min(n, r) < eps else float(np.clip(dv @ reference / (n * r), -1, 1))


def total_variation(a, b):
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum())


def weight_counterfactuals(n_full, q_full, c_full, mask, xi, exponent, eps_r=1e-6):
    """Weights every rule WOULD give to the same clients, from the same quality/consistency inputs."""
    return {rule: aggregation_weights_masked(n_full, q_full, c_full, mask, rule, xi, exponent, eps_r)[0]
            for rule in COUNTERFACTUAL_RULES}


def mean_pairwise_cosine(vectors):
    v = [x for x in vectors if np.linalg.norm(x) > 0]
    if len(v) < 2:
        return None
    m = np.array([x / np.linalg.norm(x) for x in v])
    c = m @ m.T
    return float(c[np.triu_indices(len(v), 1)].mean())


def round_weight_summary(t, arrived, w_applied, cf, clipped_updates, raw_updates, ablation):
    """Per-round comparison of the applied aggregate with the aggregate each other rule would produce."""
    flat_clip = {k: flatten(clipped_updates[k]) for k in arrived}
    flat_raw = {k: flatten(raw_updates[k]) for k in arrived}
    g_applied = sum(w_applied[k] * (flat_raw[k] if ablation == "fedavg" else flat_clip[k]) for k in arrived)
    out = dict(round=t, arrived=len(arrived), applied_rule=ablation,
               g_applied_norm=float(np.linalg.norm(g_applied)),
               mean_pairwise_cosine_updates=mean_pairwise_cosine([flat_raw[k] for k in arrived]),
               fraction_clients_clipped=float(np.mean([np.linalg.norm(flat_raw[k]) > np.linalg.norm(flat_clip[k]) + 1e-15 for k in arrived])))
    raw_mean = np.mean([flat_raw[k] for k in arrived], axis=0)
    out["client_drift"] = float(np.mean([np.linalg.norm(flat_raw[k] - raw_mean) for k in arrived]) / max(np.linalg.norm(raw_mean), 1e-300))
    out["weight_max_over_min"] = float(max(w_applied[k] for k in arrived) / max(min(w_applied[k] for k in arrived), 1e-300))
    out["weight_max_over_min_sample_count"] = float(max(cf["sample-count"][k] for k in arrived) / max(min(cf["sample-count"][k] for k in arrived), 1e-300))
    gn = max(np.linalg.norm(g_applied), 1e-300)
    for rule, w in cf.items():
        g = sum(w[k] * flat_clip[k] for k in arrived)
        out[f"tv_applied_vs_{rule}"] = total_variation(w_applied, w)
        out[f"rel_aggregate_diff_vs_{rule}"] = float(np.linalg.norm(g - g_applied) / gn)
    pi = cf["sample-count"]
    g_fedavg = sum(pi[k] * flat_raw[k] for k in arrived)  # unclipped sample-count average (FedAvg aggregation step)
    out["rel_aggregate_diff_vs_fedavg_unclipped"] = float(np.linalg.norm(g_fedavg - g_applied) / gn)
    return out
