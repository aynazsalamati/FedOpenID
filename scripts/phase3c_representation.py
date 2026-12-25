"""Phase III-C: open-set representation and subtype generalisation (frozen plan: configs/PHASE3C_REPRESENTATION_PLAN.json).

DEVELOPMENT ONLY (grouped development cache; reserved test captures, Web/Spoofing and CICIoMT2024 are never read).
Leave-one-family-out folds: family F is a pseudo-unknown and is excluded from fitting, statistics and calibration.

    .venv\\Scripts\\python.exe scripts/phase3c_representation.py [--workers 10]   -> runs/phase3c/results.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import logsumexp  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
from fedopenid.scoring import calibrate_threshold  # noqa: E402
from phase3b_openset import supcon_loss_grad  # noqa: E402

PLAN_F = PROJECT / "configs/PHASE3C_REPRESENTATION_PLAN.json"
CACHE = PROJECT / "data_manifests/ciciot2023_grouped_dev/development.csv.gz"
OUT = PROJECT / "runs/phase3c"
FOLDS = ["DDoS", "DoS", "Mirai", "Recon"]
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["M0_input_knn", "B0_family_ce", "B1_family_supcon", "H1_hier_ce", "H2_proto_subtype_holdout", "H3_proto_subtype_holdout_oe"]
STEPS, LR, PER_FAM, HID, DIM = 1500, 1e-3, 80, 64, 32


# ------------------------------------------------------------------ encoder and losses (all gradients analytic, checked in tests)
def enc_init(rng, d):
    return [rng.normal(0, np.sqrt(2 / d), (d, HID)), np.zeros(HID), rng.normal(0, np.sqrt(1 / HID), (HID, DIM)), np.zeros(DIM)]


def enc_fwd(E, X):
    a = X @ E[0] + E[1]; r = np.maximum(a, 0); return r @ E[2] + E[3], (X, a, r)


def enc_bwd(E, cache, dH):
    X, a, r = cache; dr = dH @ E[2].T * (a > 0)
    return [X.T @ dr, dr.sum(0), r.T @ dH, dH.sum(0)]


def ce(H, y, W, b):
    z = H @ W + b; lp = z - logsumexp(z, axis=1, keepdims=True); N = len(H)
    G = np.exp(lp); G[np.arange(N), y] -= 1; G /= N
    return -lp[np.arange(N), y].mean(), G @ W.T, [H.T @ G, G.sum(0)]


def proto_logits(Q, P):
    return -((Q[:, None, :] - P[None]) ** 2).sum(2)


def proto_grads(Q, P, G):
    """G = dL/dlogits (rows sum to 0). Returns dL/dQ, dL/dP for logits = -||q - p||^2."""
    dQ = 2 * G @ P - 2 * Q * G.sum(1, keepdims=True)
    dP = 2 * G.T @ Q - 2 * P * G.sum(0)[:, None]
    return dQ, dP


def proto_loss(Hs, ys, Hq, yq, fams, Hu=None, w_oe=.5):
    """Prototypical CE (Snell et al. 2017) on queries + optional PEELER negative-entropy term on pseudo-unknown queries Hu."""
    P = np.array([Hs[ys == f].mean(0) for f in fams]); idx = {f: i for i, f in enumerate(fams)}; yi = np.array([idx[v] for v in yq])
    z = proto_logits(Hq, P); lp = z - logsumexp(z, axis=1, keepdims=True); N = len(Hq)
    L = -lp[np.arange(N), yi].mean(); G = np.exp(lp); G[np.arange(N), yi] -= 1; G /= N
    dQ, dP = proto_grads(Hq, P, G); dU = None
    if Hu is not None and len(Hu):
        zu = proto_logits(Hu, P); lpu = zu - logsumexp(zu, axis=1, keepdims=True); pu = np.exp(lpu)
        negent = (pu * lpu).sum(1); L = L + w_oe * negent.mean()
        Gu = w_oe / len(Hu) * pu * (lpu - negent[:, None]); dU, dPu = proto_grads(Hu, P, Gu); dP = dP + dPu
    dS = np.zeros_like(Hs)
    for i, f in enumerate(fams):
        m = ys == f; dS[m] = dP[i] / m.sum()
    return L, dS, dQ, dU


class Adam:
    def __init__(self, params):
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]; self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = .9 * self.m[i] + .1 * g; self.v[i] = .999 * self.v[i] + .001 * g * g
            params[i] -= LR * (self.m[i] / (1 - .9 ** self.t)) / (np.sqrt(self.v[i] / (1 - .999 ** self.t)) + 1e-8)


# ------------------------------------------------------------------ training
def balanced(rng, idx_by_fam, n):
    return np.concatenate([rng.choice(ix, n, replace=len(ix) < n) for ix in idx_by_fam.values()])


def train(method, X, yf, ys, sub_of, seed):
    """X fit rows; yf family index; ys subtype index; sub_of: family index -> list of subtype indices."""
    rng = np.random.default_rng(seed); E = enc_init(rng, X.shape[1]); C = yf.max() + 1; S = ys.max() + 1
    Wf, bf = rng.normal(0, np.sqrt(1 / DIM), (DIM, C)), np.zeros(C); Ws, bs = rng.normal(0, np.sqrt(1 / DIM), (DIM, S)), np.zeros(S)
    params = E + [Wf, bf, Ws, bs]; opt = Adam(params); by_fam = {f: np.flatnonzero(yf == f) for f in range(C)}
    by_sub = {s: np.flatnonzero(ys == s) for s in range(S)}; attack_fams = [f for f in range(C) if f != 0]  # family 0 = Benign
    for _ in range(STEPS):
        E, (Wf, bf, Ws, bs) = params[:4], params[4:]; zero_heads = [np.zeros_like(p) for p in params[4:]]
        if method in ("B0_family_ce", "H1_hier_ce", "B1_family_supcon"):
            b = balanced(rng, by_fam, PER_FAM); H, cache = enc_fwd(E, X[b])
            if method == "B1_family_supcon":
                nu = np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12); Z = H / nu
                _, gZ = supcon_loss_grad(Z, yf[b], .1); dH = (gZ - Z * (Z * gZ).sum(1, keepdims=True)) / nu; hg = zero_heads
            else:
                _, dH, gf = ce(H, yf[b], Wf, bf); hg = gf + [np.zeros_like(Ws), np.zeros_like(bs)]
                if method == "H1_hier_ce":
                    _, dH2, gs = ce(H, ys[b], Ws, bs); dH = dH + dH2; hg = gf + gs
            opt.step(params, enc_bwd(E, cache, dH) + hg); continue
        # prototypical episodes with subtype holdout (H2) and family-holdout open-set term (H3)
        unk_f = rng.choice(attack_fams) if (method == "H3_proto_subtype_holdout_oe" and len(attack_fams) > 1) else None
        sup, qry, unk = [], [], []
        for f in range(C):
            subs = sub_of[f]
            if f == unk_f:
                unk.append(rng.choice(by_fam[f], PER_FAM, replace=len(by_fam[f]) < PER_FAM)); continue
            if len(subs) >= 2:
                hold = rng.choice(subs); qi = by_sub[hold]; si = np.concatenate([by_sub[s] for s in subs if s != hold])
                sup.append(rng.choice(si, PER_FAM // 2, replace=len(si) < PER_FAM // 2)); qry.append(rng.choice(qi, PER_FAM // 2, replace=len(qi) < PER_FAM // 2))
            else:
                ix = rng.permutation(by_fam[f]); h = len(ix) // 2
                sup.append(rng.choice(ix[:h], PER_FAM // 2, replace=h < PER_FAM // 2)); qry.append(rng.choice(ix[h:], PER_FAM // 2, replace=len(ix) - h < PER_FAM // 2))
        sup, qry = np.concatenate(sup), np.concatenate(qry); unk = np.concatenate(unk) if unk else np.array([], int)
        allb = np.concatenate([sup, qry, unk]); H, cache = enc_fwd(E, X[allb]); ns, nq = len(sup), len(qry)
        fams = [f for f in range(C) if f != unk_f]
        _, dS, dQ, dU = proto_loss(H[:ns], yf[sup], H[ns:ns + nq], yf[qry], fams, H[ns + nq:] if len(unk) else None)
        dH = np.concatenate([dS, dQ] + ([dU] if len(unk) else []))
        opt.step(params, enc_bwd(E, cache, dH) + zero_heads)
    return params


def embed(method, params, X):
    H = enc_fwd(params[:4], X)[0]; n = np.linalg.norm(H, axis=1)
    return (H / np.maximum(n[:, None], 1e-12) if method == "B1_family_supcon" else H), n


# ------------------------------------------------------------------ evaluation
def preprocess(Xfit, *others):
    # NaN/inf -> fit-row median (as fedopenid.preprocessing imputes); clarification of the frozen plan, documented in the report
    med = np.nanmedian(np.where(np.isinf(Xfit), np.nan, Xfit), axis=0)
    imp = lambda x: np.where(np.isfinite(x), x, med)
    t = lambda x: np.sign(imp(x)) * np.log1p(np.abs(imp(x))); f = t(Xfit); mu = f.mean(0); sd = np.maximum(f.std(0), 1e-6)
    return [(f - mu) / sd] + [(t(o) - mu) / sd for o in others]


def kth(bank, q, k=10):
    return NearestNeighbors(n_neighbors=k).fit(bank).kneighbors(q)[0][:, -1]


def scores_for(Hfit, yfit, C, H, norms):
    mu = np.array([Hfit[yfit == c].mean(0) for c in range(C)]); d = ((H[:, None] - mu[None]) ** 2).sum(2)
    resid = Hfit - mu[yfit]; cov = resid.T @ resid / len(Hfit); cov += 1e-3 * np.mean(np.diag(cov)) * np.eye(cov.shape[0]); ic = np.linalg.inv(cov)
    dm = H[:, None] - mu[None]
    return dict(proto_dist=d.min(1), mahal_tied=np.einsum("nci,ij,ncj->nc", dm, ic, dm).min(1), emb_norm=norms), d.argmin(1)


def auroc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) if len(pos) and len(neg) else None


def job(args):
    fold, seed = args
    d = pd.read_csv(CACHE, float_precision="round_trip")
    assert set(d._split) <= {"train", "val", "cal", "dev_unknown"}, "reserved data must never be present"
    feats = [c for c in d.columns if not c.startswith("_")]
    known = ["Benign"] + [f for f in FOLDS if f != fold]; fidx = {f: i for i, f in enumerate(known)}
    kn = d._family.isin(known)
    tr = d[kn & (d._split == "train")]; rng = np.random.default_rng(seed)
    seen_te = pd.Index(np.concatenate([g.sample(frac=.2, random_state=int(rng.integers(1 << 31))).index for _, g in tr.groupby("_fine")]))
    fit = tr.drop(seen_te); seen = tr.loc[seen_te]
    cal = d[kn & (d._split == "cal")]; val = d[kn & (d._split == "val")]; unk = d[d._family == fold]; bf = d[d._split == "dev_unknown"]
    Xfit, Xseen, Xcal, Xval, Xunk, Xbf = preprocess(*(x[feats].to_numpy(float) for x in (fit, seen, cal, val, unk, bf)))
    yfit = fit._family.map(fidx).to_numpy(); subs = sorted(fit._fine.unique()); sidx = {s: i for i, s in enumerate(subs)}; ysub = fit._fine.map(sidx).to_numpy()
    sub_of = {fidx[f]: sorted({sidx[s] for s in fit[fit._family == f]._fine}) for f in known}
    C = len(known); rows = []
    for method in METHODS:
        t0 = time.perf_counter()
        if method == "M0_input_knn":
            Hs = {k: v for k, v in zip(["fit", "seen", "cal", "val", "unk", "bf"], [Xfit, Xseen, Xcal, Xval, Xunk, Xbf])}
            sc = {k: dict(knn10=kth(Xfit, v)) for k, v in Hs.items() if k != "fit"}
            nnb = NearestNeighbors(n_neighbors=10).fit(Xfit)
            pred = {k: np.array([np.bincount(yfit[i], minlength=C).argmax() for i in nnb.kneighbors(Hs[k])[1]]) for k in ("seen", "val")}
            params = None
        else:
            params = train(method, Xfit, yfit, ysub, sub_of, seed)
            Hfit, nfit = embed(method, params, Xfit); sc, pred = {}, {}
            for k, X in zip(["seen", "cal", "val", "unk", "bf"], [Xseen, Xcal, Xval, Xunk, Xbf]):
                H, nrm = embed(method, params, X); s, pp = scores_for(Hfit, yfit, C, H, nrm); s["knn10"] = kth(Hfit, H); sc[k] = s
                if k in ("seen", "val"):
                    if method in ("B0_family_ce", "H1_hier_ce"):
                        pp = (H @ params[4] + params[5]).argmax(1)
                    pred[k] = pp
        tt = time.perf_counter() - t0
        yval = val._family.map(fidx).to_numpy(); yseen = seen._family.map(fidx).to_numpy()
        f1_val = f1_score(yval, pred["val"], labels=list(range(C)), average="macro", zero_division=0)
        f1_seen = f1_score(yseen, pred["seen"], labels=list(range(C)), average="macro", zero_division=0)
        ben = (val._family == "Benign").to_numpy()
        for name in sc["val"]:
            thr = calibrate_threshold(sc["cal"][name], .05); rej_val = sc["val"][name] > thr
            per_sub = pd.Series(rej_val).groupby(val._fine.to_numpy()).mean().round(3).to_dict()
            rows.append(dict(fold=fold, seed=seed, method=method, score=name, primary=(name == ("knn10" if method == "M0_input_knn" else "proto_dist")),
                             auroc_family=auroc(sc["unk"][name], sc["val"][name]),
                             auprc_family=float(average_precision_score(np.r_[np.ones(len(unk)), np.zeros(len(val))], np.r_[sc["unk"][name], sc["val"][name]])),
                             auroc_family_vs_seen=auroc(sc["unk"][name], sc["seen"][name]), auroc_bf=auroc(sc["bf"][name], sc["val"][name]),
                             auroc_unseen_vs_seen=auroc(sc["val"][name], sc["seen"][name]),
                             recall_family=float((sc["unk"][name] > thr).mean()), frr_unseen=float(rej_val.mean()), frr_seen=float((sc["seen"][name] > thr).mean()),
                             recall_bf=float((sc["bf"][name] > thr).mean()),
                             benign_false_alarm=float((rej_val[ben] | (pred["val"][ben] != 0)).mean()) if ben.any() else None,
                             f1_unseen_subtype=f1_val, f1_seen_subtype=f1_seen, per_unseen_subtype_rejection=json.dumps(per_sub),
                             n_fit=len(fit), n_unseen=len(val), n_unknown=len(unk), train_seconds=tt))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    dg = hashlib.sha256(PLAN_F.read_bytes()).hexdigest(); fr = (PROJECT / "configs/PHASE3C_REPRESENTATION_PLAN.sha256").read_text().split()[0]
    if dg != fr:
        raise SystemExit(f"plan hash {dg} != frozen {fr}")
    OUT.mkdir(parents=True, exist_ok=True); jobs = [(f, s) for f in FOLDS for s in SEEDS]; rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            rows += r; print(f"{i + 1}/{len(jobs)} {jobs[i]}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    main()
