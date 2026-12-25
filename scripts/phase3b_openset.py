"""Phase III-B open-set failure analysis and candidate scoring (frozen plan: configs/PHASE3B_OPENSET_PLAN.json).

DEVELOPMENT-ONLY. The only unknown scored is BruteForce (dev_unknown). Every statistic (class means, covariances,
PCA bases, kNN banks, SupCon encoder) is fitted on known TRAINING rows; thresholds use known CALIBRATION rows.
Any comparison of candidates on BruteForce is development-only selection.

    .venv\\Scripts\\python.exe scripts/phase3b_openset.py --part diagnostics   -> runs/phase3b/openset/diag_*.csv
    .venv\\Scripts\\python.exe scripts/phase3b_openset.py --part candidates    -> runs/phase3b/openset/candidates.csv (+ per_round.csv, embedding.csv)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import ks_2samp
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.evaluation import compute_metrics  # noqa: E402
from fedopenid.model import forward  # noqa: E402
from fedopenid.scoring import calibrate_threshold  # noqa: E402

PLAN_F = PROJECT / "configs/PHASE3B_OPENSET_PLAN.json"
OUT = PROJECT / "runs/phase3b/openset"
VER = PROJECT / "runs/phase3b/verification"
CACHE = {"G": PROJECT / "data_manifests/ciciot2023_grouped_dev", "H": PROJECT / "data_manifests/ciciot2023_dev_cache"}
SCEN = {"G": "G_clean_K4_8x60", "H": "H_clean_K4_8x60"}
ARMS = ["V1_full", "V2_primary"]
SEEDS = [42, 43, 44, 45, 46]
K_NN = 10
SCORES = ["msp", "energy", "proto_diag", "proto_cosine", "mahal_tied", "mahal_cc_lw", "knn_emb", "pca_recon_cc", "input_knn", "supcon_knn"]


def check_plan():
    d = hashlib.sha256(PLAN_F.read_bytes()).hexdigest()
    f = (PROJECT / "configs/PHASE3B_OPENSET_PLAN.sha256").read_text().split()[0]
    if d != f:
        raise SystemExit(f"open-set plan hash {d} != frozen {f}")


def load_dev(proto):
    d = pd.read_csv(CACHE[proto] / "development.csv.gz", float_precision="round_trip")
    assert set(d._split) <= {"train", "val", "cal", "dev_unknown"}, "unexpected role (reserved data must never be present)"
    return d


def l2n(h):
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)


def kth_nn(bank, q, k=K_NN, exclude_self=False):
    nn = NearestNeighbors(n_neighbors=min(k + int(exclude_self), len(bank))).fit(bank)
    return nn.kneighbors(q)[0][:, -1]


# ------------------------------------------------------------------ SupCon (numpy, central feasibility diagnostic)
def supcon_loss_grad(Z, y, tau):
    """SupCon (Khosla et al. 2020, L_out) on L2-normalised Z; returns loss and dL/dZ."""
    N = len(Z); S = Z @ Z.T / tau; np.fill_diagonal(S, -np.inf)
    P = (y[:, None] == y[None]) & ~np.eye(N, dtype=bool); npos = P.sum(1)
    lse = logsumexp(S, axis=1, keepdims=True); logp = S - lse
    valid = npos > 0
    L = -(np.where(P, logp, 0).sum(1)[valid] / npos[valid]).mean()
    sm = np.exp(logp); np.fill_diagonal(sm, 0)
    G = (sm - P / np.maximum(npos, 1)[:, None]) * valid[:, None] / valid.sum()
    return L, (G + G.T) @ Z / tau


def supcon_forward(W, X):
    a1 = X @ W[0] + W[1]; h1 = np.maximum(a1, 0); u = h1 @ W[2] + W[3]
    nu = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    return u / nu, (a1, h1, u, nu)


def supcon_train(X, y, seed, steps=1500, batch=512, lr=1e-3, tau=.1, hidden=64, dim=32):
    rng = np.random.default_rng(seed); d = X.shape[1]
    W = [rng.normal(0, np.sqrt(2 / d), (d, hidden)), np.zeros(hidden), rng.normal(0, np.sqrt(1 / hidden), (hidden, dim)), np.zeros(dim)]
    m = [np.zeros_like(w) for w in W]; v = [np.zeros_like(w) for w in W]; classes = np.unique(y); per = batch // len(classes)
    idx_c = {c: np.flatnonzero(y == c) for c in classes}; losses = []
    for t in range(1, steps + 1):
        b = np.concatenate([rng.choice(idx_c[c], per, replace=len(idx_c[c]) < per) for c in classes])
        Z, (a1, h1, u, nu) = supcon_forward(W, X[b]); L, gZ = supcon_loss_grad(Z, y[b], tau); losses.append(L)
        gu = (gZ - Z * (Z * gZ).sum(1, keepdims=True)) / nu
        gW2 = h1.T @ gu; gb2 = gu.sum(0); gh1 = gu @ W[2].T * (a1 > 0); gW0 = X[b].T @ gh1; gb0 = gh1.sum(0)
        for i, g in enumerate([gW0, gb0, gW2, gb2]):
            m[i] = .9 * m[i] + .1 * g; v[i] = .999 * v[i] + .001 * g * g
            W[i] -= lr * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    return W, losses


# ------------------------------------------------------------------ embedding scores
def fit_stats(h, y, C):
    mu = np.array([h[y == c].mean(0) for c in range(C)]); resid = h - mu[y]
    var = np.maximum((resid ** 2).mean(0), 1e-4)
    cov = resid.T @ resid / len(h); cov += 1e-3 * np.mean(np.diag(cov)) * np.eye(cov.shape[0])
    cc = []
    for c in range(C):
        lw = LedoitWolf().fit(h[y == c]); P = lw.precision_; ld = np.linalg.slogdet(lw.covariance_)[1]; cc.append((lw.location_, P, ld))
    pcs = []
    for c in range(C):
        hc = h[y == c]; m0 = hc.mean(0); U, s, Vt = np.linalg.svd(hc - m0, full_matrices=False)
        ev = s ** 2 / max((s ** 2).sum(), 1e-12); r = int(np.searchsorted(np.cumsum(ev), .95) + 1); pcs.append((m0, Vt[:r]))
    return dict(mu=mu, var=var, icov=np.linalg.inv(cov), cc=cc, pcs=pcs)


def emb_scores(p, X, st):
    h, prob = forward(p, X); z = h @ p[-2] + p[-1]; mu = st["mu"]
    d = h[:, None, :] - mu[None]
    out = dict(msp=1 - prob.max(1), energy=-logsumexp(z, axis=1), proto_diag=np.min((d ** 2 / st["var"]).sum(2), axis=1),
               proto_cosine=1 - (l2n(h) @ l2n(mu).T).max(1), mahal_tied=np.einsum("nci,ij,ncj->nc", d, st["icov"], d).min(1))
    out["mahal_cc_lw"] = np.min(np.stack([np.einsum("ni,ij,nj->n", h - m, P, h - m) + ld for m, P, ld in st["cc"]], 1), axis=1)
    pk = prob.argmax(1); rec = np.zeros(len(h))
    for c, (m0, V) in enumerate(st["pcs"]):
        s = pk == c
        if s.any():
            r = h[s] - m0; rec[s] = np.linalg.norm(r - (r @ V.T) @ V, axis=1)
    out["pca_recon_cc"] = rec
    return out, h, prob


def auroc_pos(pos, s):
    return float(roc_auc_score(pos, s)) if 0 < pos.sum() < len(pos) else None


def tpr_at_fpr(unk, s, fpr=.05):
    f, t, _ = roc_curve(unk, s); return float(np.interp(fpr, f, t))


def threshold_eval(ev, sev, cal, scal, known, rho, mode, nclients):
    pr = ev.copy(); pr["score"] = sev
    if mode == "global_client":
        thr = np.array([calibrate_threshold(scal[cal._client.to_numpy() == k], rho) for k in range(nclients)]); pr["threshold"] = thr[ev._client.to_numpy()]
    else:
        ct = cal._family.map({c: i for i, c in enumerate(known)}).to_numpy()
        thr = np.array([calibrate_threshold(scal[ct == c], rho) for c in range(len(known))])
        pr["threshold"] = thr[pr.predicted_known.map({c: i for i, c in enumerate(known)}).to_numpy()]
    pr["rejected"] = pr.score > pr.threshold; pr["final_prediction"] = np.where(pr.rejected, "Unknown", pr.predicted_known)
    return compute_metrics(pr, known, True), pr


def candidates():
    rows, prow, erow = [], [], []
    for proto in ("G", "H"):
        data = load_dev(proto).set_index(["_source", "_row"])
        for arm in ARMS:
            for seed in SEEDS:
                run = VER / SCEN[proto] / f"{arm}__seed{seed}"; b = Bundle(run); known = b.known; C = len(known); cfg = b.meta["config"]
                ca = pd.read_csv(run / "client_assignment.csv"); tr = ca[ca._split == "train"]
                ev = pd.read_csv(run / "predictions.csv"); cal = pd.read_csv(run / "calibration_scores.csv")
                assert set(ev._split) <= {"val", "dev_unknown"} and set(tr._split) == {"train"}
                Xf = lambda fr: b.pre.transform_numpy(data.loc[list(zip(fr._source, fr._row))].reset_index())
                Xtr, Xev, Xcal = Xf(tr), Xf(ev), Xf(cal); ytr = tr._family.map({c: i for i, c in enumerate(known)}).to_numpy()
                ctr, cev, ccal = tr._client.to_numpy(), ev._client.to_numpy(), cal._client.to_numpy()
                h_tr = forward(b.params, Xtr)[0]; st = fit_stats(h_tr, ytr, C)
                sev, h_ev, prob = emb_scores(b.params, Xev, st); scal, h_cal, _ = emb_scores(b.params, Xcal, st)
                # client-local kNN banks (federated-feasible: each client scores against its own training rows)
                for name, Btr, Qev, Qcal, tf in [("knn_emb", h_tr, h_ev, h_cal, l2n), ("input_knn", Xtr, Xev, Xcal, lambda x: x)]:
                    sev[name] = np.zeros(len(ev)); scal[name] = np.zeros(len(cal))
                    for k in range(cfg["clients"]):
                        bank = tf(Btr[ctr == k]); sev[name][cev == k] = kth_nn(bank, tf(Qev[cev == k])); scal[name][ccal == k] = kth_nn(bank, tf(Qcal[ccal == k]))
                W, losses = supcon_train(Xtr, ytr, seed)
                ztr, zev, zcal = (supcon_forward(W, x)[0] for x in (Xtr, Xev, Xcal))
                sev["supcon_knn"] = kth_nn(ztr, zev); scal["supcon_knn"] = kth_nn(ztr, zcal)
                unk = ev.is_unknown.to_numpy(); kn = ~unk; fam = ev._family.to_numpy()
                nb = [c for c in known if c != "Benign"]
                f1 = f1_score(fam[kn], ev.predicted_known[kn], labels=known, average="macro", zero_division=0)
                f1nb = f1_score(fam[kn], ev.predicted_known[kn], labels=nb, average="macro", zero_division=0)
                for name in SCORES:
                    base = dict(protocol=proto, arm=arm, seed=seed, score=name, known_macro_f1_before_rejection=f1, known_macro_f1_without_benign=f1nb,
                                unknown_auroc=auroc_pos(unk, sev[name]), unknown_auprc=float(average_precision_score(unk, sev[name])),
                                tpr_at_5pct_fpr_oracle=tpr_at_fpr(unk, sev[name]),
                                **{f"auroc_vs_{f}": auroc_pos(np.r_[np.ones(unk.sum(), bool), np.zeros((fam == f).sum(), bool)],
                                                              np.r_[sev[name][unk], sev[name][fam == f]]) for f in known},
                                supcon_final_loss=float(np.mean(losses[-50:])) if name == "supcon_knn" else None)
                    for rho in (.05, .10):
                        for mode in ("global_client", "class_conditional"):
                            m, _ = threshold_eval(ev, sev[name], cal, scal[name], known, rho, mode, cfg["clients"])
                            rows.append(dict(base, rho=rho, threshold_mode=mode, unknown_recall=m["unknown_recall"], known_rejection_rate=m["known_rejection_rate"],
                                             cal_rejection_nominal=rho, benign_false_alarm_rate=m.get("benign_false_alarm_rate"),
                                             benign_alert_rate=m.get("benign_alert_rate"), open_set_macro_f1=m.get("open_set_macro_f1"),
                                             run=str(run.relative_to(PROJECT))))
                # embedding geometry (train, val known, BruteForce)
                mu = st["mu"]; yev = ev.true_index.to_numpy()
                def geom(h, yy):
                    dd = np.linalg.norm(h[:, None] - mu[None], axis=2); own = dd[np.arange(len(h)), yy]; dd2 = dd.copy(); dd2[np.arange(len(h)), yy] = np.inf
                    return own.mean(), dd2.min(1).mean()
                ow_tr, ot_tr = geom(h_tr, ytr); ow_va, ot_va = geom(h_ev[kn], yev[kn])
                between = np.mean([np.linalg.norm(mu[i] - mu[j]) for i in range(C) for j in range(i + 1, C)])
                bf_near = pd.Series(np.array(known)[np.linalg.norm(h_ev[unk][:, None] - mu[None], axis=2).argmin(1)]).value_counts(normalize=True).round(3).to_dict()
                bf_pred = ev.predicted_known[unk].value_counts(normalize=True).round(3).to_dict()
                erow.append(dict(protocol=proto, arm=arm, seed=seed, within_train=ow_tr, nearest_other_train=ot_tr, within_val=ow_va, nearest_other_val=ot_va,
                                 mean_between_class_means=between, bf_dist_nearest_mean=float(np.linalg.norm(h_ev[unk][:, None] - mu[None], axis=2).min(1).mean()),
                                 known_val_dist_nearest_mean=float(np.linalg.norm(h_ev[kn][:, None] - mu[None], axis=2).min(1).mean()),
                                 norm_train=float(np.linalg.norm(h_tr, axis=1).mean()), norm_val=float(np.linalg.norm(h_ev[kn], axis=1).mean()),
                                 norm_bf=float(np.linalg.norm(h_ev[unk], axis=1).mean()), bf_nearest_class=json.dumps(bf_near), bf_predicted_class=json.dumps(bf_pred),
                                 dead_units=float((h_tr.max(0) <= 0).mean())))
                z = np.load(run / "round_checkpoints.npz"); L = len(b.params)
                for r in range(cfg["rounds"]):
                    pr_ = [z[f"round{r}_arr_{i}"] for i in range(L)]; htr_r = forward(pr_, Xtr)[0]; st_r = fit_stats(htr_r, ytr, C)
                    s_r, hev_r, pv = emb_scores(pr_, Xev, st_r)
                    s_r["knn_emb"] = np.zeros(len(ev))
                    for k in range(cfg["clients"]):
                        s_r["knn_emb"][cev == k] = kth_nn(l2n(htr_r[ctr == k]), l2n(hev_r[cev == k]))
                    prow.append(dict(protocol=proto, arm=arm, seed=seed, round=r,
                                     known_macro_f1=f1_score(yev[kn], pv[kn].argmax(1), labels=list(range(C)), average="macro", zero_division=0),
                                     **{f"auroc_{n}": auroc_pos(unk, s_r[n]) for n in ("proto_diag", "mahal_tied", "energy", "knn_emb")}))
                print(proto, arm, seed, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False); pd.DataFrame(prow).to_csv(OUT / "per_round.csv", index=False)
    pd.DataFrame(erow).to_csv(OUT / "embedding.csv", index=False)


# ------------------------------------------------------------------ model-free diagnostics
def diagnostics():
    OUT.mkdir(parents=True, exist_ok=True); ks_rows, sep_rows, knn_rows = [], [], []
    for proto in ("G", "H"):
        d = load_dev(proto); b = Bundle(VER / SCEN[proto] / "V1_full__seed42")  # preprocessor fitted on that run's training rows
        X = b.pre.transform_numpy(d); feats = [c for c in d.columns if not c.startswith("_")]
        Xr = d[feats].to_numpy(float)
        tr = (d._split == "train").to_numpy(); va = (d._split == "val").to_numpy(); bf = (d._split == "dev_unknown").to_numpy()
        for j, f in enumerate(feats):
            r = dict(protocol=proto, feature=f, ks_bf_vs_known_train=ks_2samp(Xr[bf, j], Xr[tr, j]).statistic,
                     ks_knownval_vs_known_train=ks_2samp(Xr[va, j], Xr[tr, j]).statistic)
            for fam in ("Benign", "DDoS", "DoS", "Mirai", "Recon"):
                a_ = tr & (d._family == fam).to_numpy(); b_ = va & (d._family == fam).to_numpy()
                r[f"ks_{fam}_val_vs_train"] = ks_2samp(Xr[b_, j], Xr[a_, j]).statistic if a_.any() and b_.any() else None
            ks_rows.append(r)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        def sep(mask_a, mask_b, name, note):
            Xs = X[mask_a | mask_b]; ys = mask_a[mask_a | mask_b].astype(int)
            pp = cross_val_predict(HistGradientBoostingClassifier(random_state=0), Xs, ys, cv=cv, method="predict_proba")[:, 1]
            sep_rows.append(dict(protocol=proto, comparison=name, n_a=int(mask_a.sum()), n_b=int(mask_b.sum()), cv_auroc=roc_auc_score(ys, pp), note=note))
        dev_only = "DEVELOPMENT-ONLY diagnostic (uses BruteForce labels); not a deployable detector"
        sep(bf, va & ~bf, "BruteForce vs known-val", dev_only); sep(bf, tr, "BruteForce vs known-train", dev_only)
        sep(va, tr, "known-val vs known-train (capture shift, pooled)", "known data only")
        for fam in ("Benign", "DDoS", "DoS", "Mirai", "Recon"):
            fm = (d._family == fam).to_numpy()
            if (fm & va).any() and (fm & tr).any():
                sep(fm & va, fm & tr, f"{fam}: val captures vs train captures", "known data only")
        # input-space kNN distance of every group to the pooled training bank (train rows: leave-self-out)
        s = np.zeros(len(d)); s[tr] = kth_nn(X[tr], X[tr], exclude_self=True); s[~tr] = kth_nn(X[tr], X[~tr])
        grp = d._split.where(d._split != "dev_unknown", "dev_unknown").astype(str) + ":" + d._fine.astype(str)
        for g, sg in pd.Series(s).groupby(grp.to_numpy()):
            knn_rows.append(dict(protocol=proto, group=g, n=len(sg), median_knn10_dist=float(sg.median()), mean_knn10_dist=float(sg.mean()),
                                 frac_above_train_p95=float((sg > np.quantile(s[tr], .95)).mean())))
        nn = NearestNeighbors(n_neighbors=K_NN).fit(X[tr]); idx = nn.kneighbors(X[bf])[1]
        vote = pd.Series(d._fine.to_numpy()[tr][idx].ravel()).value_counts(normalize=True).round(3)
        knn_rows.append(dict(protocol=proto, group="dev_unknown:nearest_train_fine_types", n=int(bf.sum()), note=json.dumps(vote.head(6).to_dict())))
        print(proto, "diagnostics done", flush=True)
    pd.DataFrame(ks_rows).to_csv(OUT / "diag_feature_ks.csv", index=False); pd.DataFrame(sep_rows).to_csv(OUT / "diag_separability.csv", index=False)
    pd.DataFrame(knn_rows).to_csv(OUT / "diag_input_knn.csv", index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["diagnostics", "candidates"], required=True); a = ap.parse_args()
    check_plan()
    diagnostics() if a.part == "diagnostics" else candidates()


if __name__ == "__main__":
    main()
