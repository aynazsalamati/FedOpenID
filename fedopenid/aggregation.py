"""Directional consistency, adaptive collaboration weights and clipped aggregation."""
from __future__ import annotations

import numpy as np

ABLATIONS = ("full", "no-consistency", "no-quality", "no-shift", "sample-count", "fedavg")


def c12(x):
    """Complement rounded to 12 decimals so that e.g. 1-0.9 == 0.1 exactly (legacy literals)."""
    return round(1 - x, 12)


def consistency(dv, reference, q_min=.1, eps=1e-12):
    norm = np.linalg.norm(dv); rn = np.linalg.norm(reference)
    if min(norm, rn) < eps:
        return 1., float(norm)
    return q_min + c12(q_min) * (1 + np.clip(dv @ reference / (norm * rn), -1, 1)) / 2, float(norm)


def clip_factor(norm, ablation, radius=1., eps=1e-12):
    if ablation == "fedavg":
        return 1
    return min(1, radius / (norm + eps))


def aggregation_weights(n, quality, consist, ablation="full", xi=.2, exponent=1., eps_r=1e-6, zeta=1.):
    """Weights over the successful participants only (arrays are restricted to R_t by the caller).

    pi_k = n_k^zeta / sum n^zeta;  a_k = pi_k ((eps_r + r_k) q_k)^nu;  w = (1-xi) a/sum(a) + xi pi.
    """
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}")
    if not 0 <= xi <= 1 or exponent < 0 or not 0 <= zeta <= 1:
        raise ValueError("Invalid weighting parameters")
    n = np.asarray(n, dtype=float)
    if len(n) == 0 or (n <= 0).any():
        raise ValueError("Aggregation requires participants with positive sample counts")
    pi = n ** zeta if zeta != 1 else n.copy()
    pi /= pi.sum()
    if ablation in ("fedavg", "sample-count"):
        w = pi
    else:
        qual = np.ones_like(pi) if ablation == "no-quality" else eps_r + np.asarray(quality, dtype=float)
        con = np.ones_like(pi) if ablation == "no-consistency" else np.asarray(consist, dtype=float)
        raw = pi * (qual * con) ** exponent
        w = c12(xi) * raw / raw.sum() + xi * pi
    if not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-9 or (w < 0).any():
        raise FloatingPointError(f"Invalid aggregation weights {w}")
    return w, pi


def aggregation_weights_masked(n_full, quality_full, consist_full, mask, ablation="full", xi=.2, exponent=1., eps_r=1e-6):
    """Same rule, evaluated over all K clients with pi=0 outside R_t (historical summation order).

    NumPy's pairwise summation makes sums over arrays containing zeros round differently from sums over
    the participant subset, so the full-length form is used to stay bit-identical with history.
    """
    mask = np.asarray(mask, dtype=bool)
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}")
    if not 0 <= xi <= 1 or exponent < 0:
        raise ValueError("Invalid weighting parameters")
    if not mask.any():
        raise ValueError("No successful participants")
    n_full = np.asarray(n_full, dtype=float)
    if (n_full[mask] <= 0).any():
        raise ValueError("Participants need positive sample counts")
    pi = np.zeros(len(n_full)); pi[mask] = n_full[mask]; pi /= pi.sum()
    if ablation in ("fedavg", "sample-count"):
        w = pi
    else:
        qual = np.ones(len(pi)) if ablation == "no-quality" else eps_r + np.asarray(quality_full, dtype=float)
        con = np.ones(len(pi)) if ablation == "no-consistency" else np.asarray(consist_full, dtype=float)
        raw = pi * (qual * con) ** exponent
        w = c12(xi) * raw / raw.sum() + xi * pi
    if not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-9 or (w < 0).any() or (w[~mask] != 0).any():
        raise FloatingPointError(f"Invalid aggregation weights {w}")
    return w, pi


def effective_clients(w):
    w = np.asarray(w, dtype=float)
    return float(1 / np.sum(w ** 2)) if len(w) else 0.0
