"""Phase III-B analysis of the frozen V2 verification plan (configs/PHASE3B_VERIFICATION_PLAN.json).

    .venv\\Scripts\\python.exe scripts/phase3b_analysis.py
Writes runs/phase3b/verification_runs.csv, ROBUST_AGGREGATION_COMPARISON.csv, V2_ABLATION_RESULTS.csv,
runs/phase3b/verification_criteria.json. Metrics are recomputed independently from predictions.csv for every run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from phase3_analysis import signflip  # noqa: E402
from recompute_metrics import recompute  # noqa: E402

PLAN = json.loads((PROJECT / "configs/PHASE3B_VERIFICATION_PLAN.json").read_text())
V = PROJECT / "runs/phase3b/verification"
MET = ["known_macro_f1_before_rejection", "unknown_auroc", "unknown_auprc", "unknown_recall", "known_rejection_rate", "benign_false_alarm_rate", "open_set_macro_f1"]
CLEAN = {"G_rev_x1_K4": "G_clean_K4_8x15", "G_rev_x3_K4": "G_clean_K4_8x15", "G_rev_x5_K4": "G_clean_K4_8x15",
         "G_att1of8_x3": "G_clean_K8", "G_att2of8_x3": "G_clean_K8", "G_att3of8_x3": "G_clean_K8", "G_att4of8_x3": "G_clean_K8",
         "G_dir01_x3_K4": "G_dir01_clean_K4", "G_part05_x3_K8": "G_part05_clean_K8"}


def n_attackers(flags):
    if "--update-scale" not in flags:
        return 0
    return int(flags[flags.index("--attack-clients") + 1]) if "--attack-clients" in flags else 1


def run_row(d, sc, arm, seed):
    m = json.loads((d / "metrics.json").read_text()); known = m["known_classes"]; nA = n_attackers(PLAN["scenarios"][sc]["flags"])
    pred = pd.read_csv(d / "predictions.csv"); kn = ~pred.is_unknown; nb = [c for c in known if c != "Benign"]
    row = dict(scenario=sc, arm=arm, seed=seed, n_attackers=nA, **{k: m.get(k) for k in MET})
    row["known_macro_f1_without_benign"] = f1_score(pred.loc[kn, "_family"], pred.loc[kn, "predicted_known"], labels=nb, average="macro", zero_division=0)
    hon = kn & (pred._client >= nA)
    row["honest_clients_known_macro_f1"] = f1_score(pred.loc[hon, "_family"], pred.loc[hon, "predicted_known"], labels=known, average="macro", zero_division=0)
    wd = pd.read_csv(d / "weight_diagnostics.csv")
    if nA and len(wd):
        late = wd[wd["round"] >= 1]; att, oth = late[late.client < nA], late[late.client >= nA]
        row["attacker_consistency_gap"] = float(att.consistency.mean() - oth.consistency.mean())
        row["attacker_reference_captured"] = bool(row["attacker_consistency_gap"] > 0)
        if "weight_applied" in late:
            row["attacker_weight_share"] = float(att.groupby("round").weight_applied.sum().mean())
    rr = json.loads((d / "run_record.json").read_text()); res = json.loads((d / "resource_measurements.json").read_text())
    row.update(runtime_seconds=rr.get("runtime_seconds"),
               total_comm_bytes=sum(v for k, v in res["communication_totals"].items() if k.endswith("bytes") and isinstance(v, (int, float))))
    rc = recompute(pred, known)
    row["metrics_recomputed_ok"] = all(abs(rc[k] - m[k]) <= 1e-9 for k in rc if isinstance(m.get(k), float) and rc[k] is not None)
    return row


def paired(df, sc, a, b, metric):
    x = df[(df.scenario == sc) & (df.arm == a)].set_index("seed")[metric]; y = df[(df.scenario == sc) & (df.arm == b)].set_index("seed")[metric]
    s = x.index.intersection(y.index); d = (x[s] - y[s]).astype(float).to_numpy()
    if len(d) < 2 or np.isnan(d).any():
        return None
    ci = stats.t.interval(.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else (d.mean(), d.mean())
    return dict(scenario=sc, arm=a, comparator=b, metric=metric, n=len(d), mean_a=float(x[s].mean()), mean_b=float(y[s].mean()), diff=float(d.mean()),
                sd=float(d.std(ddof=1)), ci_low=float(ci[0]), ci_high=float(ci[1]), dz=float(d.mean() / d.std(ddof=1)) if d.std() > 0 else None,
                signflip_p=signflip(d), wins=int((d > 0).sum()))


def holm(g):
    p = g.signflip_p.to_numpy(); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return g.assign(holm_p=adj)


def main():
    rows = []
    cache = PROJECT / "runs/phase3b/verification_runs.csv"
    if cache.exists() and "--recollect" not in sys.argv:
        rows = pd.read_csv(cache).drop(columns=["attack_degradation"], errors="ignore").to_dict("records")
    for sc in ([] if rows else PLAN["scenarios"]):
        for arm in PLAN["arms"]:
            for s in PLAN["seeds"]:
                d = V / sc / f"{arm}__seed{s}"
                if (d / "metrics.json").exists():
                    rows.append(run_row(d, sc, arm, s))
    df = pd.DataFrame(rows); out = PROJECT / "runs/phase3b"; df.to_csv(out / "verification_runs.csv", index=False)
    assert df.metrics_recomputed_ok.all(), "independent metric recomputation disagrees"
    for sc, cl in CLEAN.items():  # attack degradation, paired by seed
        for arm in PLAN["arms"]:
            a = df[(df.scenario == sc) & (df.arm == arm)].set_index("seed").known_macro_f1_before_rejection
            c = df[(df.scenario == cl) & (df.arm == arm)].set_index("seed").known_macro_f1_before_rejection
            for s in a.index:
                df.loc[(df.scenario == sc) & (df.arm == arm) & (df.seed == s), "attack_degradation"] = a[s] - c[s]
    df.to_csv(out / "verification_runs.csv", index=False)
    summ = df.groupby(["scenario", "arm"]).agg(**{f"{k}_mean": (k, "mean") for k in MET + ["known_macro_f1_without_benign", "honest_clients_known_macro_f1", "attack_degradation", "attacker_consistency_gap", "runtime_seconds", "total_comm_bytes"]},
                                               known_macro_f1_sd=("known_macro_f1_before_rejection", "std"), captured_seeds=("attacker_reference_captured", lambda s: int((s == True).sum())),
                                               n=("seed", "count")).reset_index()
    # family A: V2_primary vs comparators; family B: ablation
    fa, fb = [], []
    for sc in PLAN["scenarios"]:
        for b in ["V1_full", "SC_matched", "SC_clipmedian", "FedAvg", "RA_coordmedian", "RA_trimmed25", "RA_geomedian", "RA_centeredclip"]:
            r = paired(df, sc, "V2_primary", b, "known_macro_f1_before_rejection"); fa.append(r) if r else None
        for b in ["V2_classpres", "V2_noclip_refonly", "V2_noref_cliponly", "V1_shiftoff", "V1_full"]:
            for met in ("known_macro_f1_before_rejection", "benign_false_alarm_rate", "known_macro_f1_without_benign", "unknown_auroc"):
                r = paired(df, sc, "V2_primary", b, met); fb.append(r) if r else None
    fa = pd.concat([holm(g) for _, g in pd.DataFrame(fa).groupby("scenario")])
    fb = pd.concat([holm(g) for _, g in pd.DataFrame(fb).groupby(["scenario", "metric"])])
    ra = summ.merge(fa.drop(columns="arm").rename(columns={"comparator": "arm"})[["scenario", "arm", "diff", "ci_low", "ci_high", "dz", "signflip_p", "holm_p", "wins"]]
                    .rename(columns={c: f"V2primary_minus_arm_{c}" for c in ["diff", "ci_low", "ci_high", "dz", "signflip_p", "holm_p", "wins"]}), on=["scenario", "arm"], how="left")
    ra.to_csv(PROJECT / "ROBUST_AGGREGATION_COMPARISON.csv", index=False)
    abl = summ[summ.arm.isin(["V2_primary", "V2_classpres", "V2_noclip_refonly", "V2_noref_cliponly", "V1_shiftoff", "V1_full"])]
    fb.to_csv(out / "v2_ablation_contrasts.csv", index=False)
    wide = fb.pivot_table(index=["scenario", "comparator"], columns="metric", values=["diff", "ci_low", "ci_high", "holm_p"]).reset_index()
    wide.columns = ["_".join(c for c in col if c) for col in wide.columns]
    abl.merge(wide.rename(columns={"comparator": "arm"}), on=["scenario", "arm"], how="left").to_csv(PROJECT / "V2_ABLATION_RESULTS.csv", index=False)
    fa.to_csv(out / "v2_vs_comparators_contrasts.csv", index=False)
    # frozen verification criteria
    g = lambda sc, arm, col: float(summ[(summ.scenario == sc) & (summ.arm == arm)][col].iloc[0])
    c1 = {sc: g(sc, "V2_primary", "known_macro_f1_before_rejection_mean") - g(sc, "V1_full", "known_macro_f1_before_rejection_mean")
          for sc in ["G_clean_K4_8x15", "G_clean_K4_8x60", "H_clean_K4_8x60", "G_clean_K8"]}
    c2 = {sc: int(summ[(summ.scenario == sc) & (summ.arm == "V2_primary")].captured_seeds.iloc[0])
          for sc in ["G_rev_x3_K4", "G_rev_x5_K4", "G_att1of8_x3", "G_att2of8_x3", "G_dir01_x3_K4"]}
    c3 = {sc: g(sc, "V2_primary", "attack_degradation_mean") for sc in ["G_rev_x3_K4", "G_rev_x5_K4", "G_att1of8_x3"]}
    c4 = []
    for sc in PLAN["scenarios"]:
        v2 = g(sc, "V2_primary", "known_macro_f1_before_rejection_mean")
        for ra_ in [a for a in PLAN["arms"] if a.startswith("RA_")]:
            if g(sc, ra_, "known_macro_f1_before_rejection_mean") - v2 > .02:
                c4.append(dict(scenario=sc, arm=ra_, excess=g(sc, ra_, "known_macro_f1_before_rejection_mean") - v2))
    crit = dict(C1_clean_cost=dict(values=c1, pass_=all(v >= -.01 for v in c1.values())), C2_no_capture=dict(captured_seeds=c2, pass_=all(v == 0 for v in c2.values())),
                C3_bounded_damage=dict(values=c3, pass_=all(v >= -.05 for v in c3.values())), C4_ra_exceeds_v2_by_gt_0p02=c4,
                n_runs=len(df), all_metrics_recomputed_ok=bool(df.metrics_recomputed_ok.all()))
    (out / "verification_criteria.json").write_text(json.dumps(crit, indent=1, default=float)); print(json.dumps(crit, indent=1, default=float))


if __name__ == "__main__":
    main()
