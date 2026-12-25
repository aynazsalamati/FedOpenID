"""Phase III-A analysis: collect candidate runs, paired comparisons, predeclared retention rule, figures.

    .venv\\Scripts\\python.exe scripts/phase3_analysis.py [--decide]
--decide writes configs/phase3_combo_decision.json from the frozen retention rule (stage-1 results only).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from recompute_metrics import recompute  # noqa: E402

R = PROJECT / "runs/phase3"
PLAN = json.loads((PROJECT / "CANDIDATE_EXPERIMENT_PLAN.json").read_text())
PRIMARY = "known_macro_f1_before_rejection"
MET = [PRIMARY, "known_accuracy", "unknown_auroc", "unknown_auprc", "unknown_recall", "known_rejection_rate", "benign_false_alarm_rate", "open_set_macro_f1"]


def run_row(d: Path, proto, scenario, arm, seed):
    m = json.loads((d / "metrics.json").read_text()); known = m["known_classes"]
    pred = pd.read_csv(d / "predictions.csv"); kn = ~pred.is_unknown
    nb = [c for c in known if c != "Benign"]
    row = dict(protocol=proto, scenario=scenario, arm=arm, seed=seed, run_dir=str(d.relative_to(PROJECT)), **{k: m.get(k) for k in MET})
    row["known_macro_f1_without_benign"] = f1_score(pred.loc[kn, "_family"], pred.loc[kn, "predicted_known"], labels=nb, average="macro", zero_division=0)
    hon = kn & (pred._client != 0)
    row["honest_clients_known_macro_f1"] = f1_score(pred.loc[hon, "_family"], pred.loc[hon, "predicted_known"], labels=known, average="macro", zero_division=0)
    conv = pd.read_csv(d / "convergence.csv"); row["final_val_loss"] = conv.val_loss.iloc[-1]
    rd = pd.read_csv(d / "round_weight_diagnostics.csv") if (d / "round_weight_diagnostics.csv").stat().st_size > 5 else pd.DataFrame()
    if len(rd):
        row.update(tv_vs_sample_count=rd["tv_applied_vs_sample-count"].mean(), weight_max_over_min=rd["weight_max_over_min"].mean(),
                   client_drift=rd["client_drift"].mean(), fraction_clients_clipped=rd["fraction_clients_clipped"].mean())
    wd = pd.read_csv(d / "weight_diagnostics.csv") if (d / "weight_diagnostics.csv").stat().st_size > 5 else pd.DataFrame()
    if len(wd) and "weight_applied" in wd:
        late = wd[wd["round"] >= 1]; c0, oth = late[late.client == 0], late[late.client != 0]
        row.update(client0_weight_ratio=float((c0.weight_applied / c0["weight_if_sample-count"]).mean()),
                   client0_consistency_gap=float(c0.consistency.mean() - oth.consistency.mean()),
                   client0_reference_captured=bool(c0.consistency.mean() > oth.consistency.mean()),
                   quality_spread=float(late.groupby("round").quality_ema.agg(lambda s: s.max() - s.min()).mean()),
                   quality_rawf1_spearman=float(stats.spearmanr(late.quality_ema, late.local_val_macro_f1_raw).statistic))
    rr = json.loads((d / "run_record.json").read_text()); res = json.loads((d / "resource_measurements.json").read_text())
    row.update(runtime_seconds=rr.get("runtime_seconds"), training_wall_seconds=res["timing"]["training_rounds_wall_seconds"],
               total_comm_bytes=sum(v for k, v in res["communication_totals"].items() if k.endswith("bytes") and isinstance(v, (int, float))))
    # independent recomputation
    rc = recompute(pred, known); row["metrics_recomputed_ok"] = all(abs(rc[k] - m[k]) <= 1e-9 for k in rc if isinstance(m.get(k), float) and rc[k] is not None)
    return row


def collect():
    rows = []
    for proto in PLAN["protocols"]:
        for d in sorted((R / proto).glob("*__seed*")):
            if (d / "metrics.json").exists():
                arm, s = d.name.rsplit("__seed", 1); rows.append(run_row(d, proto, "none", arm, int(s)))
    for d in sorted((R / "G_stress").glob("*/*__seed*")):
        if (d / "metrics.json").exists():
            arm, s = d.name.rsplit("__seed", 1); rows.append(run_row(d, "G_grouped", d.parent.name, arm, int(s)))
    for proto in PLAN["protocols"]:  # post-hoc sensitivity arm (not used for selection)
        for d in sorted((R / "posthoc" / proto).glob("*__seed*")):
            arm, sd = d.name.rsplit("__seed", 1); rows.append(run_row(d, proto, "none", arm, int(sd)))
    for d in sorted((R / "posthoc" / "G_stress").glob("*/*__seed*")):
        arm, sd = d.name.rsplit("__seed", 1); rows.append(run_row(d, "G_grouped", d.parent.name, arm, int(sd)))
    for d in sorted((R / "G_posthoc_w2").glob("*/*__seed*")):  # post-hoc W-2 real-data check at 8x15
        arm, sd = d.name.rsplit("__seed", 1); rows.append(run_row(d, "G_grouped_8x15_posthoc", d.parent.name, arm, int(sd)))
    return pd.DataFrame(rows)


def signflip(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    sg = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float(np.mean(np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12))


def paired(df, metrics):
    out = []
    for (proto, sc), g in df.groupby(["protocol", "scenario"]):
        for ref in ("V1_full", "V1_sample_count", "V1_fedavg"):
            B = g[g.arm == ref].set_index("seed")
            if B.empty:
                continue
            for arm in sorted(set(g.arm) - {ref}):
                A = g[g.arm == arm].set_index("seed"); s = sorted(set(A.index) & set(B.index))
                for mt in metrics:
                    x = pd.to_numeric(A.loc[s, mt], errors="coerce"); y = pd.to_numeric(B.loc[s, mt], errors="coerce"); ok = x.notna() & y.notna()
                    dd = (x - y)[ok].to_numpy()
                    if len(dd) < 2:
                        continue
                    m, sd = dd.mean(), dd.std(ddof=1); h = stats.t.ppf(.975, len(dd) - 1) * sd / np.sqrt(len(dd)) if sd > 0 else 0
                    out.append(dict(protocol=proto, scenario=sc, arm=arm, versus=ref, metric=mt, n=len(dd), mean_arm=x[ok].mean(), mean_ref=y[ok].mean(),
                                    mean_diff=m, sd_diff=sd, ci95_low=m - h, ci95_high=m + h, n_arm_higher=int((dd > 0).sum()), n_ref_higher=int((dd < 0).sum()),
                                    p_signflip=signflip(dd)))
    return pd.DataFrame(out)


def decide(df, pc):
    """Frozen retention rule (CANDIDATE_EXPERIMENT_PLAN.json -> retention_rule)."""
    def diff(arm, metric, proto="G_grouped", sc="none", ref="V1_full"):
        r = pc[(pc.protocol == proto) & (pc.scenario == sc) & (pc.arm == arm) & (pc.versus == ref) & (pc.metric == metric)]
        return float(r.mean_diff.iloc[0]) if len(r) else np.nan

    def mean(arm, metric, sc):
        g = df[(df.protocol == "G_grouped") & (df.scenario == sc) & (df.arm == arm)]; return float(g[metric].mean()), g

    log, keep = {}, {}
    def noninf(arm):
        g, h = diff(arm, PRIMARY), diff(arm, PRIMARY, "H_historical")
        return (g >= -0.01 and h >= -0.02), dict(G_primary_diff=g, H_primary_diff=h)
    rob = {}
    for arm in ("C_clip_median", "C_ref_loo", "C_ref_geomedian", "C_ref_coordmedian"):
        ni, info = noninf(arm)
        wr, g1 = mean(arm, "client0_weight_ratio", "S1_reversed_x3"); cap = int(g1.client0_reference_captured.sum())
        s3, s4 = diff(arm, PRIMARY, sc="S3_honest_large_x3"), diff(arm, PRIMARY, sc="S4_heterogeneous_dirichlet_0.1")
        ok = ni and wr < 1 and cap <= 1 and s3 >= -0.01 and s4 >= -0.01
        log[arm] = dict(**info, S1_attacker_weight_ratio=wr, S1_captured_seeds=cap, S3_primary_diff=s3, S4_primary_diff=s4, passes=ok)
        rob[arm] = (ok, wr)
    keep["clip"] = rob["C_clip_median"][0]
    refs = [(a, wr) for a, (ok, wr) in rob.items() if a != "C_clip_median" and ok]
    cost = {"C_ref_coordmedian": 0, "C_ref_loo": 1, "C_ref_geomedian": 2}
    keep["reference"] = min(refs, key=lambda t: (round(t[1], 6), cost[t[0]]))[0] if refs else None
    ni, info = noninf("C_quality_bc"); s5q, _ = mean("C_quality_bc", "client0_weight_ratio", "S5_label_noise_client0_0.5"); s5v, _ = mean("V1_full", "client0_weight_ratio", "S5_label_noise_client0_0.5")
    keep["quality_bc"] = bool(ni and s5q < s5v); log["C_quality_bc"] = dict(**info, S5_noisy_weight_ratio=s5q, S5_noisy_weight_ratio_V1=s5v, passes=keep["quality_bc"])
    keep["shift"] = "v1"
    for arm, val in (("C_shift_classpres", "class_preserving"), ("C_shift_off", "off")):
        ni, info = noninf(arm); fa = diff(arm, "benign_false_alarm_rate"); ok = bool(ni and fa < 0)
        log[arm] = dict(**info, benign_false_alarm_diff=fa, passes=ok)
        if ok and keep["shift"] == "v1":
            keep["shift"] = val
    ni, info = noninf("C_prox"); dr = diff("C_prox", "client_drift"); base = mean("V1_full", "client_drift", "none")[0]; vl = diff("C_prox", "final_val_loss")
    keep["prox"] = bool(ni and dr <= -0.10 * base and vl <= 0); log["C_prox"] = dict(**info, client_drift_diff=dr, client_drift_V1=base, val_loss_diff=vl, passes=keep["prox"])
    flags = []
    if keep["clip"]:
        flags += ["--clip-mode", "median"]
    if keep["reference"]:
        flags += PLAN["arms_stage1"][keep["reference"]]
    if keep["quality_bc"]:
        flags += ["--quality-mode", "bias_corrected"]
    if keep["shift"] == "class_preserving":
        flags += ["--shift-mode", "class_preserving"]
    elif keep["shift"] == "off":
        flags += ["--ablation", "no-shift"]
    if keep["prox"]:
        flags += ["--prox-mu", "0.01"]
    return dict(rule="CANDIDATE_EXPERIMENT_PLAN.json retention_rule (applied mechanically to stage-1 results)", retained=keep, combo_flags=flags, evidence=log)


def figures(df, pc):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fd = R / "figures"; fd.mkdir(exist_ok=True); C0 = "#257de0"
    for proto in PLAN["protocols"]:
        sub = pc[(pc.protocol == proto) & (pc.scenario == "none") & (pc.versus == "V1_full")]
        mets = [PRIMARY, "unknown_auroc", "benign_false_alarm_rate", "final_val_loss"]
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
        arms = sorted(sub.arm.unique())
        for ax, mt in zip(axs, mets):
            g = sub[sub.metric == mt].set_index("arm").reindex(arms)
            ax.errorbar(g.mean_diff, range(len(arms)), xerr=[g.mean_diff - g.ci95_low, g.ci95_high - g.mean_diff], fmt="o", color=C0, capsize=3)
            ax.axvline(0, color="#6b6b6b", lw=1); ax.set_title(mt, fontsize=9); ax.grid(axis="x", color="#ececec")
            for s in ("top", "right"): ax.spines[s].set_visible(False)
        axs[0].set_yticks(range(len(arms))); axs[0].set_yticklabels(arms, fontsize=8)
        fig.suptitle(f"{proto}: arm minus V1_full, paired mean ± 95% CI (5 seeds, 8x60)", fontsize=10); fig.tight_layout()
        fig.savefig(fd / f"candidates_vs_V1_{proto}.png", dpi=150); plt.close(fig)
    st = df[df.scenario != "none"]
    if len(st):
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
        for ax, mt in zip(axs, ("client0_weight_ratio", "client0_consistency_gap", PRIMARY)):
            piv = st.groupby(["scenario", "arm"])[mt].mean().unstack()
            im = ax.imshow(piv.to_numpy(float), cmap="Blues", aspect="auto")
            ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=7); ax.set_title(mt + " (mean of 5 seeds)", fontsize=9)
            for (i, j), v in np.ndenumerate(piv.to_numpy(float)):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > np.nanmean(piv.to_numpy(float)) else "#1f1f1f")
        fig.tight_layout(); fig.savefig(fd / "stress_scenarios.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--decide", action="store_true"); a = ap.parse_args()
    df = collect(); df.to_csv(PROJECT / "CANDIDATE_RESULTS.csv", index=False)
    mets = MET + ["known_macro_f1_without_benign", "honest_clients_known_macro_f1", "final_val_loss", "tv_vs_sample_count", "weight_max_over_min",
                  "client_drift", "client0_weight_ratio", "client0_consistency_gap", "quality_spread", "quality_rawf1_spearman", "training_wall_seconds", "total_comm_bytes"]
    pc = paired(df, mets); pc.to_csv(R / "candidate_paired_comparisons.csv", index=False)
    print("runs", len(df), "recompute ok", bool(df.metrics_recomputed_ok.all()))
    if a.decide:
        dec = decide(df, pc); (PROJECT / "configs/phase3_combo_decision.json").write_text(json.dumps(dec, indent=1, default=float)); print(json.dumps(dec, indent=1, default=float))
    figures(df, pc)


if __name__ == "__main__":
    main()
