"""Phase III-A open-set scoring comparison on IDENTICAL checkpoints (no retraining).

Scores (higher = more unknown): msp, entropy, energy (-logsumexp of logits), proto_diag (V1: min shared-diagonal
Mahalanobis to class means), proto_cosine (1 - max cosine to class means of normalized embeddings),
mahalanobis_tied (min Mahalanobis with pooled within-class covariance + ridge 1e-3 x mean diagonal).
Class statistics use each client's final verified training buffer (training rows only); per-client thresholds use
known calibration rows only (rho as in the run). Development unknowns are only scored, never fitted.

    python scripts/phase3_scoring.py --runs RUN_DIR... --cache CACHE_DIR --out OUT.csv [--per-round PER_ROUND.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.evaluation import compute_metrics  # noqa: E402
from fedopenid.model import forward  # noqa: E402
from fedopenid.scoring import calibrate_threshold  # noqa: E402

SCORES = ["msp", "entropy", "energy", "proto_diag", "proto_cosine", "mahalanobis_tied"]


def logits(p, X):
    h, prob = forward(p, X)
    return h, h @ p[-2] + p[-1], prob


def class_stats(h, y, C, floor=1e-4):
    mu = np.array([h[y == c].mean(0) for c in range(C)])
    resid = h - mu[y]
    var = np.maximum((resid ** 2).mean(0), floor)                    # V1 shared diagonal (aggregate_statistics)
    cov = resid.T @ resid / len(h); cov += 1e-3 * np.mean(np.diag(cov)) * np.eye(cov.shape[0])
    return mu, var, np.linalg.inv(cov)


def all_scores(p, X, st):
    h, z, prob = logits(p, X); mu, var, icov = st
    out = dict(msp=1 - prob.max(1), entropy=-(prob * np.log(np.clip(prob, 1e-300, None))).sum(1), energy=-logsumexp(z, axis=1),
               proto_diag=np.min(((h[:, None, :] - mu[None]) ** 2 / var).sum(2), axis=1))
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12); mn = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-12)
    out["proto_cosine"] = 1 - (hn @ mn.T).max(1)
    d = h[:, None, :] - mu[None]; out["mahalanobis_tied"] = np.einsum("nci,ij,ncj->nc", d, icov, d).min(1)
    return out, prob, h


def auroc(pos, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = pos.sum(); n0 = len(s) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--per-round"); ap.add_argument("--label", default="")
    a = ap.parse_args()
    data = pd.read_csv(Path(a.cache) / "development.csv.gz", float_precision="round_trip").set_index(["_source", "_row"])
    rows, prow = [], []
    for run in map(Path, a.runs):
        b = Bundle(run); known = b.known; C = len(known); cfg = b.meta["config"]
        ca = pd.read_csv(run / "client_assignment.csv")
        tr = ca[ca._split == "train"]; ev = pd.read_csv(run / "predictions.csv"); cal = pd.read_csv(run / "calibration_scores.csv")
        Xf = lambda fr: b.pre.transform_numpy(data.loc[list(zip(fr._source, fr._row))].reset_index())
        Xtr, ytr = Xf(tr), tr._family.map({c: i for i, c in enumerate(known)}).to_numpy()
        Xev, Xcal = Xf(ev), Xf(cal); unk = ev.is_unknown.to_numpy()
        h_tr = forward(b.params, Xtr)[0]; st = class_stats(h_tr, ytr, C)
        if b.proto is not None:  # sanity: recomputed V1 prototypes equal the saved ones?
            proto_match = float(np.abs(st[0] - b.proto[0]).max())
        else:
            proto_match = None
        sev, prob, _ = all_scores(b.params, Xev, st); scal, _, _ = all_scores(b.params, Xcal, st)
        for name in SCORES:
            thr = [calibrate_threshold(scal[name][cal._client.to_numpy() == k], cfg["rho"]) for k in range(cfg["clients"])]
            pr = ev.copy(); pr["score"] = sev[name]; pr["threshold"] = np.asarray(thr)[ev._client.to_numpy()]
            pr["rejected"] = pr.score > pr.threshold; pr["final_prediction"] = np.where(pr.rejected, "Unknown", pr.predicted_known)
            m = compute_metrics(pr, known, True)
            fam = {f"auroc_vs_{f}": auroc(np.r_[np.ones(unk.sum(), bool), np.zeros((ev._family == f).sum(), bool)],
                                          np.r_[sev[name][unk], sev[name][(ev._family == f).to_numpy()]]) for f in known}
            rows.append(dict(label=a.label, run=str(run.resolve().relative_to(PROJECT)), seed=cfg["seed"], score=name, proto_recompute_max_abs_diff=proto_match,
                             **{k: m[k] for k in ("unknown_auroc", "unknown_auprc", "unknown_recall", "known_rejection_rate", "benign_false_alarm_rate", "open_set_macro_f1", "fpr95")}, **fam))
        if a.per_round and (run / "round_checkpoints.npz").exists():
            z = np.load(run / "round_checkpoints.npz"); L = len(b.params)
            for r in range(cfg["rounds"]):
                pr_ = [z[f"round{r}_arr_{i}"] for i in range(L)]
                st_r = class_stats(forward(pr_, Xtr)[0], ytr, C); s_r, _, h_ev = all_scores(pr_, Xev, st_r)
                hk = h_ev[~unk]; hu = h_ev[unk]
                prow.append(dict(label=a.label, run=str(run.resolve().relative_to(PROJECT)), seed=cfg["seed"], round=r,
                                 **{f"auroc_{n}": auroc(unk, s_r[n]) for n in SCORES},
                                 **{f"proto_auroc_vs_{f}": auroc(np.r_[np.ones(unk.sum(), bool), np.zeros((ev._family == f).sum(), bool)],
                                                                 np.r_[s_r["proto_diag"][unk], s_r["proto_diag"][(ev._family == f).to_numpy()]]) for f in known},
                                 known_embedding_norm=float(np.linalg.norm(hk, axis=1).mean()), unknown_embedding_norm=float(np.linalg.norm(hu, axis=1).mean()),
                                 dead_unit_fraction=float((h_tr.max(0) <= 0).mean()) if r == cfg["rounds"] - 1 else float((forward(pr_, Xtr)[0].max(0) <= 0).mean()),
                                 unknown_nearest_class=json.dumps(pd.Series(np.array(known)[((h_ev[unk][:, None] - st_r[0][None]) ** 2 / st_r[1]).sum(2).argmin(1)]).value_counts(normalize=True).round(3).to_dict()),
                                 mean_proto_dist_unknown=float(s_r["proto_diag"][unk].mean()), mean_proto_dist_known=float(s_r["proto_diag"][~unk].mean())))
        print(run.name, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    if prow:
        pd.DataFrame(prow).to_csv(a.per_round, index=False)


if __name__ == "__main__":
    main()
