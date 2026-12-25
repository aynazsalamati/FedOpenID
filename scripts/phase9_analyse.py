"""Phase IX analysis exactly as frozen in PHASE9_PLAN.json: P1 (family F1), S1-S8 (F2, Holm), C1-C3 (F3, Holm),
capture-cluster sensitivity and descriptive summaries. Seed-level and capture-level results are never pooled.
Usage: .venv/Scripts/python -I scripts/phase9_analyse.py <endpoints_csv> <out_dir> [--clusters CSV]
"""
import json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats

GRID = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]; SAFE = "clean_K4_8x60"
ALPHA, DRAWS, SF_SEED = 0.05, 200_000, 9001
SEED_TESTS = [("P1", "F1", "A5_V2", "A0_SC", "F1_all", "grid", 0.01),
              ("S1", "F2", "A1_Q", "A0_SC", "F1_all", "grid", 0.01), ("S2", "F2", "A3_C_GM", "A0_SC", "F1_all", "grid", 0.01),
              ("S3", "F2", "A5_V2", "A3_C_GM", "F1_all", "grid", 0.0), ("S4", "F2", "A3_C_GM", "A2_C_avg", "F1_all", "grid", 0.0),
              ("S5", "F2", "A5_V2", "A4_QC_avg", "F1_all", "grid", 0.0), ("S6", "F2", "A5_V2", "B1_GM_orig", "F1_all", "grid", -0.01),
              ("S7", "F2", "A5_V2", "A0_SC", "F1_all", "safety", -0.01), ("S8", "F2", "A5_V2", "A0_SC", "F1_attack", "grid", 0.01)]
CAP_TESTS = [("C1", "A5_V2", "A0_SC", 0.0), ("C2", "A5_V2", "A3_C_GM", 0.0), ("C3", "A5_V2", "B1_GM_orig", -0.01)]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def seed_values(df, arm, metric, which, seeds):
    sub = df[(df.arm == arm) & (df.scenario.isin(GRID if which == "grid" else [SAFE]))]
    piv = sub.pivot_table(index="seed", columns="scenario", values=metric)
    need = GRID if which == "grid" else [SAFE]
    return piv.reindex(index=seeds, columns=need)


def paired(df, a, b, metric, which, seeds):
    """Per-seed contrast; a missing run is imputed with the worst case for the arm favoured by H1 (a -> 0, b -> 1)."""
    va = seed_values(df, a, metric, which, seeds).fillna(0.0).mean(1); vb = seed_values(df, b, metric, which, seeds).fillna(1.0).mean(1)
    miss = int(seed_values(df, a, metric, which, seeds).isna().sum().sum() + seed_values(df, b, metric, which, seeds).isna().sum().sum())
    return (va - vb).to_numpy(), miss


def tests(d, margin):
    x = d - margin; n = len(x); m = x.mean(); sd = x.std(ddof=1)
    t = m / (sd / np.sqrt(n)) if sd > 0 else (np.inf if m > 0 else -np.inf)
    p_t = float(stats.t.sf(t, n - 1)) if np.isfinite(t) else float(t < 0)
    s = np.random.default_rng(SF_SEED).choice([-1.0, 1.0], size=(DRAWS, n)) @ x / n
    p_sf = float((1 + (s >= m - 1e-15).sum()) / (1 + DRAWS))
    return m + margin, (m + margin) - stats.t.ppf(0.95, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan, p_t, p_sf


def main():
    ep, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    cl = sys.argv[sys.argv.index("--clusters") + 1] if "--clusters" in sys.argv else None
    df = pd.read_csv(ep); seeds = sorted(df.seed.unique())
    rows = []
    for tid, fam, a, b, metric, which, margin in SEED_TESTS:
        d, miss = paired(df, a, b, metric, which, seeds); est, lcb, p_t, p_sf = tests(d, margin)
        rows.append(dict(test=tid, family=fam, contrast=f"{a} - {b}", endpoint=metric, scenarios=which, margin=margin, n=len(d),
                         imputed_runs=miss, mean_diff=est, one_sided_95_lcb=lcb, p_t=p_t, p_signflip=p_sf, p_both=max(p_t, p_sf)))
    r = pd.DataFrame(rows)
    r["p_holm"] = r.p_both
    f2 = r.family == "F2"; r.loc[f2, "p_holm"] = holm(r.loc[f2, "p_both"])
    r["reject"] = r.p_holm < ALPHA
    r.to_csv(os.path.join(out, "seed_level_results.csv"), index=False)

    # capture level (F3): acc_j averaged over seeds within arm, grid scenarios only
    acc = [c for c in df.columns if c.startswith("acc__")]
    g = df[df.scenario.isin(GRID)].groupby("arm")[acc].mean()
    crow = []
    for tid, a, b, margin in CAP_TESTS:
        dj = (g.loc[a] - g.loc[b]).dropna(); x = dj - margin
        w = stats.wilcoxon(x, alternative="greater") if len(x) > 1 and (x != 0).any() else None
        tt = stats.ttest_1samp(x, 0, alternative="greater") if len(x) > 1 else None
        rr = dict(test=tid, family="F3", contrast=f"{a} - {b}", margin=margin, n_captures=len(dj), mean_dj=float(dj.mean()),
                  median_dj=float(dj.median()), p_wilcoxon=float(w.pvalue) if w else np.nan, p_t_check=float(tt.pvalue) if tt else np.nan)
        if cl:
            c = pd.read_csv(cl).set_index("capture").cluster
            cm = dj.groupby(dj.index.str.replace("acc__", "", regex=False).map(c)).mean() - margin
            ws = stats.wilcoxon(cm, alternative="greater") if len(cm) > 1 and (cm != 0).any() else None
            rr.update(n_clusters=len(cm), sens_cluster_p_wilcoxon=float(ws.pvalue) if ws else np.nan)
        crow.append(rr)
    c = pd.DataFrame(crow); c["p_holm"] = holm(c.p_wilcoxon.fillna(1.0)); c["reject"] = c.p_holm < ALPHA
    c.to_csv(os.path.join(out, "capture_level_results.csv"), index=False)
    (g.T.rename(index=lambda s: s.replace("acc__", ""))).to_csv(os.path.join(out, "per_capture_acc_by_arm.csv"))

    # descriptive only
    num = [m for m in ["F1_all", "F1_attack", "f1_Benign", "f1_DDoS", "f1_DoS", "f1_Mirai", "f1_Recon"] if m in df]
    df.groupby(["scenario", "arm"])[num].agg(["mean", "std", "count"]).to_csv(os.path.join(out, "descriptive_by_scenario_arm.csv"))
    print(r[["test", "contrast", "endpoint", "n", "mean_diff", "p_t", "p_signflip", "p_holm", "reject"]].to_string())
    print(c.to_string())


if __name__ == "__main__":
    main()
