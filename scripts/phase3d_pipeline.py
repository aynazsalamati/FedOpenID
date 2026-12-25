"""Phase III-D hierarchical novelty pipeline (frozen plan configs/PHASE3D_PLAN.json). DEVELOPMENT ONLY.

Outputs per row: 'familiar: family X' | 'novel: likely family X' | 'novel: family uncertain'. Never 'unknown family'.
    --part A : LOFO folds x seeds x {M0,B0,H1} x {base,ctx}        -> runs/phase3d/partA.csv (+ rows_seed42.csv.gz)
    --part B : engine checkpoints V2/V1/SC/FedAvg/central (no retraining) -> runs/phase3d/partB.csv
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
from fedopenid.scoring import calibrate_threshold  # noqa: E402
from phase3c_representation import enc_fwd, preprocess, train  # noqa: E402

OUT = PROJECT / "runs/phase3d"
CACHE = PROJECT / "data_manifests/ciciot2023_grouped_dev/development.csv.gz"
FOLDS, SEEDS = ["DDoS", "DoS", "Mirai", "Recon"], [42, 43, 44, 45, 46]
CONFIGS = [(r, f) for f in ("base", "ctx") for r in ("M0", "B0", "H1")]
ARMS_B = {"V2_primary": "runs/phase3b/verification/G_clean_K4_8x60/V2_primary__seed{s}", "V1_full": "runs/phase3b/verification/G_clean_K4_8x60/V1_full__seed{s}",
          "SC_matched": "runs/phase3b/verification/G_clean_K4_8x60/SC_matched__seed{s}", "FedAvg": "runs/phase3b/verification/G_clean_K4_8x60/FedAvg__seed{s}",
          "Central": "runs/phase3/G_grouped/REF_central_matched__seed{s}"}


def check_plan():
    a = hashlib.sha256((PROJECT / "configs/PHASE3D_PLAN.json").read_bytes()).hexdigest()
    if a != (PROJECT / "configs/PHASE3D_PLAN.sha256").read_text().split()[0]:
        raise SystemExit("PHASE3D plan hash mismatch")


def kth(bank, q, k=10, self_in_bank=False):
    return NearestNeighbors(n_neighbors=k + int(self_in_bank)).fit(bank).kneighbors(q)[0][:, -1]


def tau_attribution(conf, correct, target=.80):
    """Smallest confidence threshold whose selective accuracy on the calibration rows is >= target (inf if none)."""
    if len(conf) == 0:
        return np.inf
    o = np.argsort(-conf); c, ok = conf[o], correct[o]; acc = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    feas = np.flatnonzero(acc >= target)
    return float(c[feas.max()]) if len(feas) else np.inf


def decide(s, conf, pred, tau_nov, tau_att):
    nov = s > tau_nov; att = nov & (conf >= tau_att)
    return nov, att, np.where(~nov, "familiar", np.where(att, "novel_likely", "novel_uncertain"))


def endpoints(sets, tau_nov, tau_att, fam_ix_benign=0):
    """sets: name -> dict(s, conf, pred, y or None). Returns endpoint dict."""
    st, v, u = sets["seen_test"], sets["val"], sets["unk"]
    r = {}
    r["E1_auroc"] = float(roc_auc_score(np.r_[np.zeros(len(st["s"])), np.ones(len(v["s"]) + len(u["s"]))], np.r_[st["s"], v["s"], u["s"]]))
    r["E1_auroc_unseen_vs_seen"] = float(roc_auc_score(np.r_[np.zeros(len(st["s"])), np.ones(len(v["s"]))], np.r_[st["s"], v["s"]]))
    r["E1_auroc_unk_vs_seen"] = float(roc_auc_score(np.r_[np.zeros(len(st["s"])), np.ones(len(u["s"]))], np.r_[st["s"], u["s"]]))
    r["auroc_unk_vs_unseen"] = float(roc_auc_score(np.r_[np.zeros(len(v["s"])), np.ones(len(u["s"]))], np.r_[v["s"], u["s"]]))
    n_st, _, _ = decide(st["s"], st["conf"], st["pred"], tau_nov, tau_att)
    r["E1_fpr_seen"] = float(n_st.mean()); r["E1_tpr_unseen"] = float((v["s"] > tau_nov).mean()); r["E1_tpr_unk"] = float((u["s"] > tau_nov).mean())
    labs = sorted(set(st["y"]))
    r["E2_familiar_f1"] = float(f1_score(st["y"][~n_st], st["pred"][~n_st], labels=labs, average="macro", zero_division=0)) if (~n_st).any() else None
    r["E2_familiar_coverage"] = float((~n_st).mean())
    nv, av, _ = decide(v["s"], v["conf"], v["pred"], tau_nov, tau_att)
    r["E3_coverage"] = float(av[nv].mean()) if nv.any() else 0.
    r["E3_selective_acc"] = float((v["pred"][av] == v["y"][av]).mean()) if av.any() else None
    nu, au, _ = decide(u["s"], u["conf"], u["pred"], tau_nov, tau_att)
    r["E4_unknown_misattribution"] = float(((~nu) | au).mean()); r["E4_unknown_uncertain"] = float((nu & ~au).mean())
    b = v["y"] == fam_ix_benign
    r["E5_benign_alarm"] = float(((nv | (v["pred"] != fam_ix_benign))[b]).mean()) if b.any() else None
    r["E6_unseen_subtype_f1"] = float(f1_score(v["y"], v["pred"], labels=labs, average="macro", zero_division=0))
    r["tau_att_finite"] = bool(np.isfinite(tau_att))
    if "bf" in sets:
        bf = sets["bf"]; nb, ab, _ = decide(bf["s"], bf["conf"], bf["pred"], tau_nov, tau_att)
        r["bf_tpr"] = float(nb.mean()); r["bf_misattribution"] = float(((~nb) | ab).mean())
    return r


# ------------------------------------------------------------------ part A
def job_a(args):
    fold, seed = args
    d = pd.read_csv(CACHE, float_precision="round_trip"); assert set(d._split) <= {"train", "val", "cal", "dev_unknown"}
    ctx = pd.read_csv(OUT / "context_features.csv.gz"); assert (ctx._source.values == d._source.values).all() and (ctx._row.values == d._row.values).all()
    base = [c for c in d.columns if not c.startswith("_")]; cc = [c for c in ctx.columns if c.startswith("ctx_")]
    known = ["Benign"] + [f for f in FOLDS if f != fold]; fidx = {f: i for i, f in enumerate(known)}; kn = d._family.isin(known)
    tr = d[kn & (d._split == "train")]; rng = np.random.default_rng(seed); part = {}
    for _, g in tr.groupby("_fine"):
        ix = g.index.to_numpy()[rng.permutation(len(g))]; a, b = int(.70 * len(ix)), int(.85 * len(ix))
        part.setdefault("fit", []).append(ix[:a]); part.setdefault("seen_cal", []).append(ix[a:b]); part.setdefault("seen_test", []).append(ix[b:])
    idx = {k: np.concatenate(v) for k, v in part.items()}
    idx.update(cal=d.index[kn & (d._split == "cal")].to_numpy(), val=d.index[kn & (d._split == "val")].to_numpy(),
               unk=d.index[d._family == fold].to_numpy(), bf=d.index[d._split == "dev_unknown"].to_numpy())
    y = d._family.map(fidx).fillna(-1).astype(int).to_numpy(); fit = d.loc[idx["fit"]]
    subs = sorted(fit._fine.unique()); sidx = {s: i for i, s in enumerate(subs)}; ysub = fit._fine.map(sidx).to_numpy()
    sub_of = {fidx[f]: sorted({sidx[s] for s in fit[fit._family == f]._fine}) for f in known}
    full = pd.concat([d[base], ctx[cc]], axis=1)
    rows, per_row = [], []
    for rep, fs in CONFIGS:
        cols = base if fs == "base" else base + cc
        names = ["fit", "seen_cal", "seen_test", "cal", "val", "unk", "bf"]
        mats = dict(zip(names, preprocess(*(full.loc[idx[n], cols].to_numpy(float) for n in names))))
        yfit = y[idx["fit"]]; C = len(known)
        if rep == "M0":
            nn = NearestNeighbors(n_neighbors=10).fit(mats["fit"]); emb = mats
            def clf(X):
                ii = nn.kneighbors(X)[1]; votes = np.stack([np.bincount(yfit[r], minlength=C) for r in ii]) / 10.
                return votes.argmax(1), votes.max(1)
        else:
            params = train("B0_family_ce" if rep == "B0" else "H1_hier_ce", mats["fit"], yfit, ysub, sub_of, seed)
            emb = {n: enc_fwd(params[:4], X)[0] for n, X in mats.items()}
            def clf(X, params=params):
                p = softmax(enc_fwd(params[:4], X)[0] @ params[4] + params[5], axis=1); return p.argmax(1), p.max(1)
        sets = {}
        for n in names[1:]:
            pr, cf = clf(mats[n]); sets[n] = dict(s=kth(emb["fit"], emb[n]), conf=cf, pred=pr, y=y[idx[n]])
        tau_nov = calibrate_threshold(sets["seen_cal"]["s"], .05)
        c = sets["cal"]; nc = c["s"] > tau_nov
        tau_att = tau_attribution(c["conf"][nc], (c["pred"] == c["y"])[nc])
        r = endpoints(sets, tau_nov, tau_att)
        rows.append(dict(fold=fold, seed=seed, representation=rep, features=fs, config=f"{rep}_{fs}", tau_nov=tau_nov, tau_att=tau_att, **r))
        if seed == 42:
            for n in ("seen_test", "val", "unk"):
                z = sets[n]; per_row.append(pd.DataFrame(dict(fold=fold, config=f"{rep}_{fs}", set=n, s=z["s"], conf=z["conf"], pred=z["pred"], y=z["y"], tau_nov=tau_nov, tau_att=tau_att)))
    return rows, (pd.concat(per_row) if per_row else None)


# ------------------------------------------------------------------ part B
def job_b(args):
    arm, seed = args
    from fedopenid.artifacts import Bundle
    from fedopenid.model import forward
    run = PROJECT / ARMS_B[arm].format(s=seed); b = Bundle(run); known = b.known; fidx = {f: i for i, f in enumerate(known)}
    data = pd.read_csv(CACHE, float_precision="round_trip").set_index(["_source", "_row"])
    ca = pd.read_csv(run / "client_assignment.csv"); tr = ca[ca._split == "train"].reset_index(drop=True)
    ev = pd.read_csv(run / "predictions.csv"); cal = pd.read_csv(run / "calibration_scores.csv")
    X = lambda fr: b.pre.transform_numpy(data.loc[list(zip(fr._source, fr._row))].reset_index())
    out = {}
    for name, fr in (("train", tr), ("ev", ev), ("cal", cal)):
        h, p = forward(b.params, X(fr)); out[name] = (h, p)
    rng = np.random.default_rng(seed); K = int(tr._client.max()) + 1
    s_seen, y_seen, pr_seen, cf_seen, cl_seen = [], [], [], [], []; taus = np.zeros(K)
    def score(Hq, cq):
        s = np.zeros(len(Hq))
        for k in range(K):
            m = cq == k
            if m.any():
                s[m] = kth(out["train"][0][tr._client.to_numpy() == k], Hq[m])
        return s
    for k in range(K):
        ik = np.flatnonzero(tr._client.to_numpy() == k); sub = rng.choice(ik, int(.15 * len(ik)), replace=False)
        sk = kth(out["train"][0][ik], out["train"][0][sub], self_in_bank=True); taus[k] = calibrate_threshold(sk, .05)
        s_seen.append(sk); y_seen.append(tr._family.map(fidx).to_numpy()[sub]); pr_seen.append(out["train"][1][sub].argmax(1)); cf_seen.append(out["train"][1][sub].max(1)); cl_seen.append(np.full(len(sub), k))
    cs = np.concatenate(cl_seen)
    s_ev = score(out["ev"][0], ev._client.to_numpy()); s_cal = score(out["cal"][0], cal._client.to_numpy())
    # per-client novelty thresholds -> normalise scores by the client's tau so one global rule applies
    sets = dict(seen_test=dict(s=np.concatenate(s_seen) / taus[cs], conf=np.concatenate(cf_seen), pred=np.concatenate(pr_seen), y=np.concatenate(y_seen)))
    unk = ev.is_unknown.to_numpy(); yev = ev._family.map(fidx).fillna(-1).astype(int).to_numpy()
    sev = s_ev / taus[ev._client.to_numpy()]; pev, cev = out["ev"][1].argmax(1), out["ev"][1].max(1)
    sets["val"] = dict(s=sev[~unk], conf=cev[~unk], pred=pev[~unk], y=yev[~unk]); sets["unk"] = dict(s=sev[unk], conf=cev[unk], pred=pev[unk], y=yev[unk])
    scal = s_cal / taus[cal._client.to_numpy()]; ycal = cal._family.map(fidx).to_numpy(); pcal, ccal = out["cal"][1].argmax(1), out["cal"][1].max(1)
    nc = scal > 1; tau_att = tau_attribution(ccal[nc], (pcal == ycal)[nc])
    r = endpoints(sets, 1.0, tau_att)
    r["known_macro_f1_closed_val"] = float(f1_score(yev[~unk], pev[~unk], labels=list(range(len(known))), average="macro", zero_division=0))
    return [dict(arm=arm, seed=seed, tau_att=tau_att, seen_proxy="IN-SAMPLE leave-self-out training rows", unknown_set="BruteForce", **r)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["A", "B"], required=True); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    check_plan(); OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "A":
        jobs = [(f, s) for f in FOLDS for s in SEEDS]; rows, rr = [], []
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (r, pr) in enumerate(ex.map(job_a, jobs)):
                rows += r; rr += [pr] if pr is not None else []; print(f"A {i + 1}/{len(jobs)}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "partA.csv", index=False); pd.concat(rr).to_csv(OUT / "rows_seed42.csv.gz", index=False)
    else:
        jobs = [(arm, s) for arm in ARMS_B for s in SEEDS]; rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(job_b, jobs):
                rows += r
        pd.DataFrame(rows).to_csv(OUT / "partB.csv", index=False)


if __name__ == "__main__":
    main()
