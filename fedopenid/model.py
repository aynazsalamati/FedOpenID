"""NumPy ReLU MLP with softmax output, recency-weighted local SGD (Section 4).

Operation order deliberately matches the historical scripts so that legacy configurations are
bit-for-bit reproducible (see tests/test_legacy_equivalence.py).
"""
from __future__ import annotations

import numpy as np


def init_params(rng, d: int, hidden, n_classes: int, scheme: str = "legacy"):
    hidden = tuple(int(h) for h in hidden)
    if not hidden or min(hidden) < 1 or d < 1 or n_classes < 2:
        raise ValueError("Invalid architecture")
    if scheme == "legacy":
        if len(hidden) != 1:
            raise ValueError("legacy initialisation is defined for one hidden layer; use 'he'")
        H = hidden[0]
        return [rng.normal(0, .05, (d, H)), np.zeros(H), rng.normal(0, .05, (H, n_classes)), np.zeros(n_classes)]
    if scheme == "he":  # historical train_deep_gate.py: He-normal hidden layers, N(0,.05) output layer
        params, fan_in = [], d
        for H in hidden:
            params += [rng.normal(0, np.sqrt(2 / fan_in), (fan_in, H)), np.zeros(H)]
            fan_in = H
        params += [rng.normal(0, .05, (fan_in, n_classes)), np.zeros(n_classes)]
        return params
    raise ValueError(f"Unknown initialisation {scheme!r}")


def n_hidden(p) -> int:
    return len(p) // 2 - 1


def activations(p, x):
    hs = []
    a = x
    for i in range(n_hidden(p)):
        a = np.maximum(0, a @ p[2 * i] + p[2 * i + 1])
        hs.append(a)
    return hs


def forward(p, x):
    """Return (last hidden representation, softmax probabilities)."""
    hs = activations(p, x)
    h = hs[-1]
    z = h @ p[-2] + p[-1]
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(axis=1, keepdims=True)


def logits(p, x):
    h = activations(p, x)[-1]
    return h @ p[-2] + p[-1]


def flatten(p):
    return np.concatenate([v.ravel() for v in p])


def sampling_weights(y, age, alarm, class_balance, lambda_base=.01, lambda_shift=.03, class_preserving=False):
    w = np.exp(-(lambda_base + lambda_shift * alarm) * age)
    if class_preserving:
        # V2: recency only re-orders samples WITHIN a class; each class keeps its mass (equal if class_balance,
        # else its empirical share), so recency cannot shift class priors (e.g. away from early-arriving Benign).
        counts = np.bincount(y); mass = np.bincount(y, weights=w)
        w = w / mass[y] * (1. if class_balance else counts[y])
        return w / w.sum()
    if class_balance:
        counts = np.bincount(y)
        w = w / counts[y]
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise FloatingPointError("Non-finite or zero recency weights")
    return w / total


def fit(p, x, y, age, alarm, steps, learning_rate, rng, class_balance=False, batch=128,
        weight_decay=1e-4, lambda_base=.01, lambda_shift=.03, class_preserving=False, prox_mu=0.):
    """Recency-weighted SGD: indices sampled with probability proportional to the weights (Eq. 4.x)."""
    if len(y) == 0:
        raise ValueError("Empty training buffer")
    if (y < 0).any():
        raise ValueError("Unknown-family samples cannot enter local training")
    model = [v.copy() for v in p]
    anchor = [v.copy() for v in p] if prox_mu else None
    w = sampling_weights(y, age, alarm, class_balance, lambda_base, lambda_shift, class_preserving)
    L = n_hidden(model)
    for _ in range(steps):
        ix = rng.choice(len(y), size=min(batch, len(y)), replace=True, p=w)
        xb = x[ix]
        hs = activations(model, xb)
        h = hs[-1]
        z = h @ model[-2] + model[-1]
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        prob = e / e.sum(axis=1, keepdims=True)
        prob[np.arange(len(ix)), y[ix]] -= 1
        prob /= len(ix)
        grads = [None] * len(model)
        grads[-2] = h.T @ prob
        grads[-1] = prob.sum(0)
        delta = prob
        for layer in range(L - 1, -1, -1):
            dh = (delta @ model[2 * layer + 2].T) * (hs[layer] > 0)
            inp = xb if layer == 0 else hs[layer - 1]
            grads[2 * layer] = inp.T @ dh
            grads[2 * layer + 1] = dh.sum(0)
            delta = dh
        if prox_mu:  # FedProx (Li et al., 2020): + mu/2 ||w - w_global||^2
            grads = [g + prox_mu * (v - w0) for g, v, w0 in zip(grads, model, anchor)]
        model = [v - learning_rate * (g + weight_decay * v) for v, g in zip(model, grads)]
    if not all(np.isfinite(v).all() for v in model):
        raise FloatingPointError("Non-finite parameters after local training")
    return model
