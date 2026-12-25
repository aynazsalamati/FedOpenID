"""Phase VIII (I-07): numerical cross-check of the Phase V and Phase VI F/R novelty-scoring implementations.

Read-only. Uses only CICIoT2023 development rows (training banks, calibration rows, seen holdout) of existing
Phase VI clean_K4_8x60 pipeline runs; no CICIoMT2024 rows, no thresholds changed, nothing retrained.
Phase V path  = loop body of scripts/phase4_confirmation.py (kth() helper, separate vote index for R).
Phase VI path = loop body of scripts/phase6_external.py (single NearestNeighbors index per client).
Both are compared on identical inputs; the Phase VI runner's stored F/R_fpr_seen_ciciot2023 is also re-derived.
Output: runs/phase8/scoring_crosscheck.csv + .json
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
import phase4_confirmation as pc  # noqa: E402
import phase6_external as p6  # noqa: E402
from fedopenid.scoring import calibrate_threshold  # noqa: E402
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.model import forward  # noqa: E402


def rtrans(Rt):
    med = np.nanmedian(np.where(np.isinf(Rt), np.nan, Rt), 0)
    t = lambda x: np.sign(np.where(np.isfinite(x), x, med)) * np.log1p(np.abs(np.where(np.isfinite(x), x, med)))
    return t, t(Rt).mean(0), np.maximum(t(Rt).std(0), 1e-6)


def phase5_path(kind, H, raw, cl, ytr, K, k, nk):  # transcribed from phase4_confirmation.py
    S = {nm: np.zeros(len(cl[nm])) for nm in cl if nm != "tr"}; pr = {}; cf = {}
    for c in range(K):
        if kind == "F":
            bank = H["tr"][cl["tr"] == c]; feats = H
        else:
            t, mu, sd = rtrans(raw["tr"][cl["tr"] == c]); feats = {nm: (t(raw[nm]) - mu) / sd for nm in raw}; bank = feats["tr"][cl["tr"] == c]
            nn = NearestNeighbors(n_neighbors=k).fit(bank); yc = ytr[cl["tr"] == c]
        for nm in S:
            m = cl[nm] == c
            if m.any():
                S[nm][m] = pc.kth(bank, feats[nm][m], k)
                if kind == "R":
                    ii = nn.kneighbors(feats[nm][m])[1]; v = np.stack([np.bincount(yc[r], minlength=nk) for r in ii]) / k
                    pr.setdefault(nm, np.zeros(len(cl[nm]), int))[m] = v.argmax(1); cf.setdefault(nm, np.zeros(len(cl[nm])))[m] = v.max(1)
    return S, pr, cf


def phase6_path(kind, H, raw, cl, ytr, K, k, nk):  # transcribed from phase6_external.py
    S = {nm: np.zeros(len(cl[nm])) for nm in cl if nm != "tr"}; pr = {}; cf = {}
    for c in range(K):
        if kind == "F":
            fe = H
        else:
            t, mu, sd = rtrans(raw["tr"][cl["tr"] == c]); fe = {nm: (t(raw[nm]) - mu) / sd for nm in raw}
        bank = fe["tr"][cl["tr"] == c]; nn = NearestNeighbors(n_neighbors=k).fit(bank)
        for nm in S:
            m = cl[nm] == c
            if m.any():
                dist, ii = nn.kneighbors(fe[nm][m]); S[nm][m] = dist[:, -1]
                if kind == "R":
                    v = np.stack([np.bincount(ytr[cl["tr"] == c][r], minlength=nk) for r in ii]) / k
                    pr.setdefault(nm, np.zeros(len(cl[nm]), int))[m] = v.argmax(1); cf.setdefault(nm, np.zeros(len(cl[nm])))[m] = v.max(1)
    return S, pr, cf


def main():
    P = p6.load_plan("external"); k, rho = P["pipelines"]["k"], P["pipelines"]["rho"]
    data = pd.read_pickle(PROJECT / P["dev_cache"]).set_index(["_source", "_row"])
    seen0 = pd.read_csv(PROJECT / P["seen_holdout"], float_precision="round_trip")
    ep = pd.read_csv(PROJECT / "runs/external/endpoints_per_run.csv")
    rows = []
    for arm in ("V2", "SC_clipmedian", "Central"):
        for seed in (2000, 2001, 2002):
            d = PROJECT / "runs/external/runs/clean_K4_8x60" / f"{arm}__seed{seed}"
            m = json.loads((d / "metrics.json").read_text()); known = m["known_classes"]; fidx = {f: i for i, f in enumerate(known)}; feats = m["features"]
            b = Bundle(d); ca = pd.read_csv(d / "client_assignment.csv"); tr = ca[ca._split == "train"].reset_index(drop=True); cal = pd.read_csv(d / "calibration_scores.csv")
            seen = seen0.copy(); seen["_client"] = pc.assign_seen(seen, ca, seed); K = int(tr._client.max()) + 1
            fr = {"tr": data.loc[list(zip(tr._source, tr._row))].reset_index(), "cal": data.loc[list(zip(cal._source, cal._row))].reset_index(), "seen": seen}
            H = {nm: forward(b.params, b.pre.transform_numpy(f))[0] for nm, f in fr.items()}
            raw = {nm: f[feats].to_numpy(float) for nm, f in fr.items()}
            cl = {"tr": tr._client.to_numpy(), "cal": cal._client.to_numpy(), "seen": seen._client.to_numpy()}
            ytr = tr._family.map(fidx).to_numpy(); is_cal = (seen._seen_role == "seen_cal").to_numpy()
            for kind in ("F", "R"):
                a5 = phase5_path(kind, H, raw, cl, ytr, K, k, len(known)); a6 = phase6_path(kind, H, raw, cl, ytr, K, k, len(known))
                tau = lambda S: np.array([calibrate_threshold(S["seen"][(cl["seen"] == c) & is_cal], rho) if ((cl["seen"] == c) & is_cal).any()
                                          else calibrate_threshold(S["seen"][is_cal], rho) for c in range(K)])
                t5, t6 = tau(a5[0]), tau(a6[0])
                fpr = lambda S, t: float(((S["seen"] / t[cl["seen"]])[~is_cal] > 1).mean())
                run = ep[(ep.scenario == "clean_K4_8x60") & (ep.arm == arm) & (ep.seed == seed)]
                stored = float(run[f"{kind}_fpr_seen_ciciot2023"].iloc[0]) if len(run) and f"{kind}_fpr_seen_ciciot2023" in run else np.nan
                rows.append(dict(arm=arm, seed=seed, pipeline=kind,
                                 max_abs_score_diff=max(float(np.abs(a5[0][n] - a6[0][n]).max()) for n in a5[0]),
                                 max_abs_tau_diff=float(np.abs(t5 - t6).max()),
                                 vote_pred_identical=all(np.array_equal(a5[1][n], a6[1][n]) for n in a5[1]) if kind == "R" else None,
                                 vote_conf_max_diff=max(float(np.abs(a5[2][n] - a6[2][n]).max()) for n in a5[2]) if kind == "R" else None,
                                 fpr_seen_phase5_path=fpr(a5[0], t5), fpr_seen_phase6_path=fpr(a6[0], t6), fpr_seen_runner_stored=stored))
            print(rows[-2:], flush=True)
    out = PROJECT / "runs/phase8"; out.mkdir(parents=True, exist_ok=True); df = pd.DataFrame(rows); df.to_csv(out / "scoring_crosscheck.csv", index=False)
    summ = dict(runs=len(df) // 2, max_abs_score_diff=float(df.max_abs_score_diff.max()), max_abs_tau_diff=float(df.max_abs_tau_diff.max()),
                r_votes_identical=bool(df.vote_pred_identical.dropna().all()),
                max_abs_fpr_seen_vs_runner=float(np.nanmax(np.abs(df.fpr_seen_phase5_path - df.fpr_seen_runner_stored))),
                note="Both implementations call sklearn NearestNeighbors (k=10, default metric) and fedopenid.scoring.calibrate_threshold; "
                     "external-row ownership differs by design (Phase V: client of the capture assignment; Phase VI: label-independent random owner, seed+999).")
    (out / "scoring_crosscheck.json").write_text(json.dumps(summ, indent=1)); print(summ)


if __name__ == "__main__":
    main()
