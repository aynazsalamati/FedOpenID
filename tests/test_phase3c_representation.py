"""Phase III-C: finite-difference checks of the analytic gradients (CE, prototypical, PEELER entropy, encoder)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase3c_representation import ce, enc_bwd, enc_fwd, proto_loss  # noqa: E402


def _fd(f, A, e=1e-6):
    g = np.zeros_like(A)
    for i in np.ndindex(A.shape):
        Ap = A.copy(); Ap[i] += e; Am = A.copy(); Am[i] -= e; g[i] = (f(Ap) - f(Am)) / (2 * e)
    return g


def test_ce_grad():
    r = np.random.default_rng(0); H = r.normal(size=(7, 4)); W = r.normal(size=(4, 3)); b = r.normal(size=3); y = r.integers(0, 3, 7)
    _, dH, (dW, db) = ce(H, y, W, b)
    assert np.allclose(dH, _fd(lambda A: ce(A, y, W, b)[0], H), atol=1e-6)
    assert np.allclose(dW, _fd(lambda A: ce(H, y, A, b)[0], W), atol=1e-6)


def test_proto_and_peeler_grads():
    r = np.random.default_rng(1); Hs = r.normal(size=(9, 4)); ys = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    Hq = r.normal(size=(6, 4)); yq = np.array([0, 1, 2, 0, 1, 2]); Hu = r.normal(size=(5, 4)); fams = [0, 1, 2]
    L, dS, dQ, dU = proto_loss(Hs, ys, Hq, yq, fams, Hu)
    assert np.allclose(dS, _fd(lambda A: proto_loss(A, ys, Hq, yq, fams, Hu)[0], Hs), atol=1e-6)
    assert np.allclose(dQ, _fd(lambda A: proto_loss(Hs, ys, A, yq, fams, Hu)[0], Hq), atol=1e-6)
    assert np.allclose(dU, _fd(lambda A: proto_loss(Hs, ys, Hq, yq, fams, A)[0], Hu), atol=1e-6)


def test_encoder_backprop():
    r = np.random.default_rng(2); X = r.normal(size=(5, 3))
    E = [r.normal(size=(3, 64)), r.normal(size=64) * .1, r.normal(size=(64, 32)) * .1, np.zeros(32)]; T = r.normal(size=(5, 32))
    f = lambda E0: (enc_fwd([E0] + E[1:], X)[0] * T).sum()
    H, c = enc_fwd(E, X); g = enc_bwd(E, c, T)
    assert np.allclose(g[0], _fd(f, E[0]), atol=1e-5)
