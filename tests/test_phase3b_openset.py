"""Phase III-B: numpy SupCon gradient check and kNN helper."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase3b_openset import kth_nn, l2n, supcon_forward, supcon_loss_grad  # noqa: E402


def test_supcon_gradient_matches_finite_differences():
    rng = np.random.default_rng(0); X = rng.normal(size=(12, 5)); y = rng.integers(0, 3, 12)
    W = [rng.normal(size=(5, 6)), rng.normal(size=6) * .1, rng.normal(size=(6, 4)), rng.normal(size=4) * .1]
    def loss(W):
        return supcon_loss_grad(supcon_forward(W, X)[0], y, .5)[0]
    Z, (a1, h1, u, nu) = supcon_forward(W, X); _, gZ = supcon_loss_grad(Z, y, .5)
    gu = (gZ - Z * (Z * gZ).sum(1, keepdims=True)) / nu; gW2 = h1.T @ gu; gW0 = X.T @ (gu @ W[2].T * (a1 > 0))
    for i, g in ((0, gW0), (2, gW2)):
        num = np.zeros_like(W[i]); e = 1e-6
        for idx in np.ndindex(W[i].shape):
            Wp = [w.copy() for w in W]; Wp[i][idx] += e; Wm = [w.copy() for w in W]; Wm[i][idx] -= e
            num[idx] = (loss(Wp) - loss(Wm)) / (2 * e)
        assert np.allclose(num, g, atol=1e-5)


def test_kth_nn_exclude_self():
    B = np.arange(20.)[:, None]
    assert np.allclose(kth_nn(B, B, k=1, exclude_self=True), 1) and np.allclose(kth_nn(B, B, k=1), 0)
    assert np.allclose(np.linalg.norm(l2n(np.ones((3, 4))), axis=1), 1)
