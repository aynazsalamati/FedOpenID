"""Phase V independent recomputation (separate implementation; does not import the runner or sklearn).

1. Recomputes closed-set endpoints (f1_dr, f1_DDoS, f1_Recon) from every run's predictions.csv (test-role rows of the reserved
   groups) and novelty endpoints (F/R tpr_dr, fpr_seen) from pipeline_rows.csv.gz; compares with endpoints_per_run.csv.
2. Recomputes H1-H5 (scipy ttest_1samp, own Holm, exact/Monte-Carlo sign-flip with a different RNG path) from the
   independently recomputed endpoints, with the plan's worst-case missing-run rule; compares with primary_hypotheses.csv.
Writes HYPOTHESIS_TEST_RESULTS.csv and CONFIRMATORY_RESULTS_PER_SEED.csv at the repository root and
runs/confirmation/independent_recompute.json.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
P = json.loads((PROJECT / "FINAL_CONFIRMATION_PLAN.json").read_text())
M = P["modes"]["confirm"]; O = PROJECT / M["output_dir"]; DR = P["evaluation"]["dr_families"]


def f1_binary(y, p, c):
    tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def recompute_run(run):
    d = PROJECT / run; pr = pd.read_csv(d / "predictions.csv")
    ev = pr[(pr._split == "test") & pr._fine.isin(M["evaluation_groups"])]
    e = ev[ev._family.isin(DR)]; y, p = e._family.to_numpy(), e.predicted_known.to_numpy()
    out = {f"f1_{c}": f1_binary(y, p, c) for c in DR}; out["f1_dr"] = float(np.mean([out[f"f1_{c}"] for c in DR]))
    out["n_eval_rows"] = len(ev)
    pf = d / "pipeline_rows.csv.gz"
    if pf.exists():
        r = pd.read_csv(pf)
        for k in ("F", "R"):
            a = r[(r.pipeline == k) & (r.set == "eval") & r._family.isin(DR)]; s = r[(r.pipeline == k) & (r.set == "seen_test")]
            out[f"{k}_tpr_dr"] = float((a.score_norm > 1).mean()); out[f"{k}_fpr_seen"] = float((s.score_norm > 1).mean())
    return out


def signflip(x, n_mc=200000):
    x = np.asarray(x, float); n = len(x); obs = x.mean()
    if n <= 16:
        null = np.array([np.mean(np.array(s) * np.abs(x)) for s in itertools.product([-1, 1], repeat=n)]); return float(np.mean(null >= obs - 1e-15))
    rng = np.random.Generator(np.random.PCG64(20261219)); null = ((rng.integers(0, 2, (n_mc, n)) * 2 - 1) * np.abs(x)).mean(1)
    return float((1 + np.sum(null >= obs - 1e-15)) / (n_mc + 1))


def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[o])); res = np.empty(m); res[o] = adj
    return res


def main():
    ep = pd.read_csv(O / "endpoints_per_run.csv"); rec = pd.DataFrame([recompute_run(r) for r in ep.run])
    cmp = {}
    for c in rec.columns:
        if c in ep.columns and c != "n_eval_rows":
            m = ep[c].notna() | rec[c].notna(); cmp[c] = float(np.nanmax(np.abs(ep.loc[m, c].astype(float).to_numpy() - rec.loc[m, c].astype(float).to_numpy())))
    per_seed = pd.concat([ep[["scenario", "arm", "seed", "run"]], rec.add_prefix("recomputed_")], axis=1).merge(ep, on=["scenario", "arm", "seed", "run"])
    per_seed.to_csv(PROJECT / "CONFIRMATORY_RESULTS_PER_SEED.csv", index=False)
    seeds = M["seeds"]; R = ep[["scenario", "arm", "seed"]].join(rec); rows = []
    get = lambda sc, arm, col: R[(R.scenario == sc) & (R.arm == arm)].set_index("seed")[col].reindex(seeds)
    for hid, h in P["statistical_analysis_plan"]["primary_hypotheses"].items():
        if h["type"] == "paired_difference":
            diffs = []; miss = 0
            for sc in h["scenarios"]:
                a, b = get(sc, h["arm"], h["metric"]), get(sc, h["comparator"], h["metric"]); miss += int(a.isna().sum() + b.isna().sum())
                diffs.append((a.fillna(0.0) - b.fillna(b.max())).to_numpy())
            est = np.mean(diffs, 0); x = est - h["null_value"]
        else:
            v = get(h["scenarios"][0], h["arm"], h["metric"]); miss = int(v.isna().sum()); est = v.fillna(h["worst_case_if_missing"]).to_numpy()
            x = (est - h["null_value"]) * (1 if h["alternative"] == "greater" else -1)
        t = stats.ttest_1samp(x, 0.0, alternative="greater"); ci = stats.t.interval(0.95, len(est) - 1, loc=est.mean(), scale=stats.sem(est))
        rows.append(dict(hypothesis=hid, statement=h["statement"], metric=h["metric"], null_value=h["null_value"], alternative=h["alternative"],
                         n_seeds=len(est), missing_values_imputed_worst_case=miss, estimate=est.mean(), sd_over_seeds=est.std(ddof=1),
                         ci95_low=ci[0], ci95_high=ci[1], t_stat=t.statistic, p_t_one_sided=t.pvalue, p_signflip_one_sided=signflip(x),
                         seeds_favouring_alternative=int((x > 0).sum())))
    H = pd.DataFrame(rows); H["p_holm"] = holm(H.p_t_one_sided.to_numpy()); H["reject_H0_holm_0.05"] = H.p_holm < P["statistical_analysis_plan"]["alpha_familywise"]
    pr = pd.read_csv(O / "primary_hypotheses.csv").set_index("hypothesis")
    H["runner_estimate"] = H.hypothesis.map(pr.estimate); H["runner_p_holm"] = H.hypothesis.map(pr.p_holm); H["runner_reject"] = H.hypothesis.map(pr["reject_H0_at_0.05"])
    H["agrees_with_runner"] = (np.abs(H.estimate - H.runner_estimate) < 1e-9) & (np.abs(H.p_holm - H.runner_p_holm) < 1e-9) & (H["reject_H0_holm_0.05"] == H.runner_reject.astype(bool))
    H.to_csv(PROJECT / "HYPOTHESIS_TEST_RESULTS.csv", index=False)
    (O / "independent_recompute.json").write_text(json.dumps(dict(max_abs_endpoint_difference=cmp, runs=len(ep), hypotheses_agree=bool(H.agrees_with_runner.all())), indent=1))
    print(json.dumps(cmp, indent=1)); print(H[["hypothesis", "estimate", "ci95_low", "ci95_high", "p_t_one_sided", "p_signflip_one_sided", "p_holm", "reject_H0_holm_0.05", "agrees_with_runner"]].to_string())


if __name__ == "__main__":
    main()
