"""Phase XI post-hoc diagnostics (read-only).

Summarises the saved Phase IX weight_diagnostics.csv for all 80 seeds (3000-3079)
of the six weighted arms and links them with the frozen per-run endpoints.
It does not train, score, tune or read any test feature value; it only reads
logged training-time diagnostics and the already-frozen endpoint CSV.
POST-HOC / EXPLORATORY: not part of the frozen Phase IX hypotheses.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs", "phase9", "main", "runs")
OUT = os.path.join(ROOT, "results", "phase11_posthoc")
NA = {"rev_x1_K4": 1, "rev_x3_K4": 1, "rev_x5_K4": 1, "att1of8_x3": 1, "att2of8_x3": 2,
      "att3of8_x3": 3, "att4of8_x3": 4, "clean_K4_8x60": 0}
ARMS = ["A0_SC", "A1_Q", "A2_C_avg", "A3_C_GM", "A4_QC_avg", "A5_V2"]
SEEDS = range(3000, 3080)
RNG = np.random.default_rng(20261220)


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def run_metrics(sc, na, arm, seed):
    f = os.path.join(RUNS, sc, f"{arm}__seed{seed}", "weight_diagnostics.csv")
    d = pd.read_csv(f)
    d["att"] = d.client < na
    r = dict(scenario=sc, arm=arm, seed=seed)
    g = d.groupby("round")
    if na:
        wa = g.apply(lambda x: x.loc[x.att, "weight_applied"].sum(), include_groups=False)
        r["attacker_weight_share"] = wa.mean()
        r["attacker_weight_share_last10"] = wa.iloc[-10:].mean()
        r["attacker_pi_share"] = g.apply(lambda x: x.loc[x.att, "sample_count_factor_pi"].sum(), include_groups=False).mean()
        c = d.dropna(subset=["cosine_to_reference"])
        r["auroc_cos"] = auroc(~c.att, c.cosine_to_reference)
        per_round = c.groupby("round").apply(lambda x: auroc(~x.att, x.cosine_to_reference), include_groups=False).dropna()
        r["frac_rounds_perfect_sep"] = float((per_round == 1.0).mean()) if len(per_round) else np.nan
        r["auroc_quality"] = auroc(~d.att, d.quality_ema)
        r["cos_att"] = c.loc[c.att, "cosine_to_reference"].mean()
        r["cos_hon"] = c.loc[~c.att, "cosine_to_reference"].mean()
        r["norm_ratio_after_clip"] = d.loc[d.att, "update_norm_after_clip"].mean() / d.loc[~d.att, "update_norm_after_clip"].mean()
        # weight an ideal filter (zero attacker weight) would give: 0; weight V2 floors guarantee:
        r["attacker_weight_if_full"] = g.apply(lambda x: x.loc[x.att, "weight_if_full"].sum(), include_groups=False).mean()
    else:
        r["weight_max_over_min"] = (g.weight_applied.max() / g.weight_applied.min()).mean()
    return r


def ci_mean(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan, np.nan)
    m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [run_metrics(sc, na, arm, s) for sc, na in NA.items() for arm in ARMS for s in SEEDS]
    D = pd.DataFrame(rows)
    E = pd.read_csv(os.path.join(ROOT, "results", "phase9", "endpoints_primary_behaviour.csv"),
                    usecols=["scenario", "arm", "seed", "F1_all", "F1_attack", "f1_Benign", "f1_Mirai"])
    D = D.merge(E, on=["scenario", "arm", "seed"], how="left", validate="one_to_one")
    assert D.F1_all.notna().all() and len(D) == 8 * 6 * 80
    D.to_csv(os.path.join(OUT, "diagnostics_per_run.csv"), index=False)

    # 1. scenario x arm summary with 95% t-intervals over 80 seeds
    metrics = ["attacker_weight_share", "attacker_weight_share_last10", "attacker_pi_share", "auroc_cos",
               "frac_rounds_perfect_sep", "auroc_quality", "norm_ratio_after_clip", "F1_all"]
    out = []
    for (sc, arm), x in D.groupby(["scenario", "arm"], sort=False):
        rec = dict(scenario=sc, arm=arm, n_seeds=len(x))
        for m in metrics:
            if x[m].notna().any():
                mu, lo, hi = ci_mean(x[m]); rec[m] = mu; rec[m + "_lo"] = lo; rec[m + "_hi"] = hi
        if NA[sc]:
            rec["frac_runs_auroc_eq_1"] = float((x.auroc_cos == 1.0).mean())
        out.append(rec)
    S = pd.DataFrame(out).round(4)
    S.to_csv(os.path.join(OUT, "diagnostics_summary_ci.csv"), index=False)

    # 2. association of residual attacker weight with F1 (attack scenarios only)
    A = D[D.scenario.map(NA) > 0].copy()
    assoc = []
    for sc, x in A.groupby("scenario", sort=False):
        rho, p = stats.spearmanr(x.attacker_weight_share, x.F1_all)
        # cluster bootstrap over seeds (arms share seed -> resample seeds)
        seeds = x.seed.unique(); bs = []
        for _ in range(2000):
            ss = RNG.choice(seeds, len(seeds)); xb = pd.concat([x[x.seed == s] for s in ss])
            bs.append(stats.spearmanr(xb.attacker_weight_share, xb.F1_all)[0])
        # within-arm, across seeds
        within = [stats.spearmanr(y.attacker_weight_share, y.F1_all)[0] for _, y in x.groupby("arm")]
        assoc.append(dict(scenario=sc, n=len(x), spearman_rho_pooled=rho, p_naive=p,
                          rho_boot_lo=np.nanpercentile(bs, 2.5), rho_boot_hi=np.nanpercentile(bs, 97.5),
                          median_within_arm_rho=np.nanmedian(within)))
    # fixed-effects slope: F1_all ~ attacker_weight_share + scenario dummies
    X = pd.get_dummies(A.scenario, drop_first=False).astype(float)
    X["w"] = A.attacker_weight_share.values
    beta, *_ = np.linalg.lstsq(X.values, A.F1_all.values, rcond=None)
    slope = beta[-1]
    seeds = A.seed.unique(); bs = []
    for _ in range(2000):
        ss = RNG.choice(seeds, len(seeds)); idx = np.concatenate([np.where(A.seed.values == s)[0] for s in ss])
        b, *_ = np.linalg.lstsq(X.values[idx], A.F1_all.values[idx], rcond=None); bs.append(b[-1])
    excl_att4 = A[A.scenario != "att4of8_x3"]
    X2 = pd.get_dummies(excl_att4.scenario).astype(float); X2["w"] = excl_att4.attacker_weight_share.values
    slope2 = np.linalg.lstsq(X2.values, excl_att4.F1_all.values, rcond=None)[0][-1]
    assoc_df = pd.DataFrame(assoc).round(4)
    assoc_df.to_csv(os.path.join(OUT, "association_weight_vs_F1.csv"), index=False)
    fe = dict(model="F1_all ~ scenario FE + attacker_weight_share (attack scenarios, 6 weighted arms, 80 seeds)",
              slope_F1_per_unit_weight=float(slope), slope_boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              slope_excluding_att4of8=float(slope2),
              interpretation="observational association across arms/seeds; not causal",
              bootstrap="2000 resamples of seeds (cluster), seed 20261220")

    # 3. pooled detection summary
    det = (A.groupby("arm").agg(auroc_cos_mean=("auroc_cos", "mean"), frac_auroc1=("auroc_cos", lambda v: (v == 1).mean()),
                                auroc_quality_mean=("auroc_quality", "mean")).round(4))
    det.to_csv(os.path.join(OUT, "detection_by_arm.csv"))
    json.dump(dict(fixed_effects=fe, n_runs=len(D), seeds="3000-3079", label="POST-HOC EXPLORATORY"),
              open(os.path.join(OUT, "posthoc_summary.json"), "w"), indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = ["scenario", "arm", "attacker_weight_share", "attacker_weight_share_lo", "attacker_weight_share_hi",
            "auroc_cos", "frac_runs_auroc_eq_1", "frac_rounds_perfect_sep", "auroc_quality", "F1_all"]
    print(S[[c for c in cols if c in S]].to_string(index=False)); print(assoc_df.to_string(index=False)); print(json.dumps(fe, indent=1)); print(det)


if __name__ == "__main__":
    main()
