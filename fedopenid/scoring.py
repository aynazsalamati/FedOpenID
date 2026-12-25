"""Unknownness scores, prototype statistics and local threshold calibration."""
from __future__ import annotations

import numpy as np

from .model import forward


class PrototypeUnavailable(ValueError):
    """A known class has no verified embedding; no prototype is invented."""


def softmax_score(p, x):
    return 1 - forward(p, x)[1].max(axis=1)


def client_statistics(embeddings, labels, classes):
    h = np.asarray(embeddings, dtype=np.float64); y = np.asarray(labels)
    if h.ndim != 2 or len(h) != len(y) or not np.isfinite(h).all():
        raise ValueError('Invalid embeddings')
    if ((y < 0) | (y >= classes)).any():
        raise ValueError('Only known class labels are allowed')
    counts = np.bincount(y, minlength=classes).astype(np.int64)
    sums = np.zeros((classes, h.shape[1])); squares = np.zeros_like(sums)
    np.add.at(sums, y, h); np.add.at(squares, y, h * h)
    return counts, sums, squares


def aggregate_statistics(updates, variance_floor=1e-4):
    if not updates or variance_floor <= 0:
        raise ValueError('No statistics or invalid variance floor')
    counts = sum((u[0] for u in updates)); sums = sum((u[1] for u in updates)); squares = sum((u[2] for u in updates))
    if np.any(counts <= 0):
        raise PrototypeUnavailable(f'Prototype unavailable for classes: {np.flatnonzero(counts <= 0).tolist()}')
    means = sums / counts[:, None]
    residual = (squares - counts[:, None] * means ** 2).sum(axis=0) / counts.sum()
    variance = np.maximum(residual, variance_floor)
    if not np.isfinite(means).all() or not np.isfinite(variance).all():
        raise FloatingPointError('Nonfinite prototype statistics')
    return means, variance, counts


def prototype_distance(embeddings, means, variance):
    return np.min(np.sum((embeddings[:, None, :] - means[None, :, :]) ** 2 / variance, axis=2), axis=1)


def make_prototypes(p, X, y, buffers, classes):
    """Each client encodes only its current verified buffer with the shared encoder."""
    messages = []
    for ids in buffers:
        h, _ = forward(p, X[ids]); messages.append(client_statistics(h, y[ids], classes))
    return aggregate_statistics(messages)


def unknown_scores(p, x, mode, proto=None):
    if mode == 'softmax':
        return softmax_score(p, x)
    if mode == 'prototype':
        if proto is None:
            raise PrototypeUnavailable('Prototype scoring requested without prototypes')
        h, _ = forward(p, x)
        return prototype_distance(h, proto[0], proto[1])
    raise ValueError(f'Unknown score mode {mode!r}')


def calibrate_threshold(scores, rho):
    """tau = u_(j), j = ceil((1-rho) M): empirical rejection on the calibration set is <= rho."""
    if not 0 < rho < 1:
        raise ValueError('rho must be in (0, 1)')
    s = np.sort(np.asarray(scores, dtype=float))
    if len(s) == 0:
        raise ValueError('Empty calibration set; open-set deployment must be deferred')
    if not np.isfinite(s).all():
        raise FloatingPointError('Non-finite calibration scores')
    return float(s[int(np.ceil((1 - rho) * len(s))) - 1])
