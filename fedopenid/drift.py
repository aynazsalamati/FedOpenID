"""Moment-based feature-shift score (full covariance, eta_Sigma = 1)."""
from __future__ import annotations

import numpy as np


def moment_shift_score(a, b):
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Shift windows need at least two samples")
    d = a.shape[1]
    return float(np.linalg.norm(a.mean(0) - b.mean(0)) / np.sqrt(d)
                 + np.linalg.norm(np.cov(a, rowvar=False) - np.cov(b, rowvar=False)) / d)
