"""Phase VI publication figures (PNG 300 dpi + PDF) and tables (CSV + Markdown) for the CICIoMT2024 external evaluation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]; P = json.loads((PROJECT / "EXTERNAL_EVALUATION_PLAN.json").read_text())
O = PROJECT / "runs/external"; FIG = O / "figures"; TAB = O / "tables"; FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
ARMS = list(P["arms"]); SC = list(P["scenarios"]); SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False, "savefig.dpi": 300})
ep = pd.read_csv(O / "endpoints_per_run.csv"); es = pd.read_csv(PROJECT / "runs/external_sens/endpoints_per_run.csv"); H = pd.read_csv(PROJECT / "EXTERNAL_HYPOTHESIS_RESULTS.csv")


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2 or v.std() == 0:
        return (v.mean() if len(v) else np.nan,) * 3 + (len(v),)
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return v.mean(), v.mean() - h, v.mean() + h, len(v)


def save(f, n):
    f.savefig(FIG / f"{n}.png", bbox_inches="tight"); f.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); plt.close(f)


def md(t):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n" + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False))


# Figure 1: X1-X5, primary (26 features) with the 34-feature sensitivity estimate
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
for ax, ids, xl in ((axs[0], ["X1", "X2", "X3"], "Paired difference in CICIoMT2024 known-family F1"), (axs[1], ["X4", "X5"], "Novelty-flag rate (pipeline F, V2)")):
    for i, hid in enumerate(ids):
        y = len(ids) - 1 - i
        for j, (an, col, dy) in enumerate((("external", SERIES[0], .1), ("external_sens", SERIES[1], -.12))):
            r = H[(H.analysis == an) & (H.hypothesis == hid)].iloc[0]
            ax.plot([r.ci95_low, r.ci95_high], [y + dy] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(r.estimate, y + dy, "o" if j == 0 else "s", ms=7 if j == 0 else 5.5, color=col, mec="white", mew=1.5,
                    label=("primary, 26 features" if j == 0 else "sensitivity, 34 features (descriptive)") if i == 0 and ax is axs[0] else None)
        r = H[(H.analysis == "external") & (H.hypothesis == hid)].iloc[0]
        ax.plot([r.null_value] * 2, [y - .25, y + .25], color=INK, lw=1.2, ls=(0, (3, 2)))
        ax.text(1.0, y + .42, f"{hid}  {'reject H0' if r['reject_H0_holm_0.05'] else 'not rejected'} (Holm p={r.p_holm:.3g})", transform=ax.get_yaxis_transform(), ha="right", fontsize=7.5)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids[::-1]); ax.set_xlabel(xl); ax.set_ylim(-.5, len(ids) - .15); ax.grid(axis="y", visible=False)
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.07)); save(fig, "fig1_external_hypotheses")

# Figure 2: f1_known by scenario and arm (primary)
fig, ax = plt.subplots(figsize=(7.2, 5.6)); off = np.linspace(.3, -.3, len(ARMS))  # legend order top-to-bottom within each scenario band
for j, arm in enumerate(ARMS):
    for i, sc in enumerate(SC):
        v = ep[(ep.scenario == sc) & (ep.arm == arm)].f1_known
        if len(v):
            m, lo, hi, _ = ci(v); y = len(SC) - 1 - i + off[j]
            ax.plot([lo, hi], [y, y], color=SERIES[j], lw=1.5); ax.plot(m, y, "o", ms=4.5, color=SERIES[j], mec="white", mew=.8, label=arm if i == 0 else None)
ax.set_yticks(range(len(SC))); ax.set_yticklabels(SC[::-1]); ax.set_xlabel("CICIoMT2024 known-family F1 (DDoS, DoS, Recon; mean, 95% CI over 20 training seeds)")
ax.grid(axis="y", visible=False)
[ax.axhline(k + .5, color="#d0d0d0", lw=.6, zorder=0) for k in range(len(SC) - 1)]; ax.set_ylim(-.5, len(SC) - .5); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.45, 1.1)); save(fig, "fig2_external_f1_by_scenario_arm")

# Figure 3: novelty-flag rate by family, V2, clean_K4_8x60 (F and R pipelines)
v2 = ep[(ep.scenario == "clean_K4_8x60") & (ep.arm == "V2")]
fams = [("MQTT\n(unknown)", "tpr_novel"), ("Spoofing\n(secondary\nunknown)", "tpr_secondary"), ("Benign", "novel_rate_Benign"), ("DDoS", "novel_rate_DDoS"), ("DoS", "novel_rate_DoS"), ("Recon", "novel_rate_Recon")]
fig, ax = plt.subplots(figsize=(7.2, 2.8)); w = .36
for k, (pl, col) in enumerate((("F", SERIES[0]), ("R", SERIES[2]))):
    for i, (lab, m) in enumerate(fams):
        vals = v2[f"{pl}_{m}"]; x = i + (k - .5) * w
        ax.bar(x, vals.mean(), w * .92, color=col, label=f"pipeline {pl}" if i == 0 else None)
        ax.plot(x + np.random.default_rng(i * 3 + k).uniform(-w / 5, w / 5, len(vals)), vals, ".", ms=3, color=INK, alpha=.5)
ax.axhline(.1, color=INK, lw=1, ls=(0, (3, 2))); ax.axhline(.5, color=INK2, lw=1, ls=(0, (1, 2)))
ax.set_xticks(range(len(fams))); ax.set_xticklabels([f[0] for f in fams]); ax.set_ylim(0, 1.05); ax.set_ylabel("Share flagged novel (dots: seeds)")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.15)); ax.grid(axis="x", visible=False); save(fig, "fig3_external_novelty_by_family")

# Tables
H.to_csv(TAB / "table1_hypotheses.csv", index=False)
t2 = []
for sc in SC:
    for arm in ARMS:
        g = ep[(ep.scenario == sc) & (ep.arm == arm)]
        if len(g):
            m, lo, hi, n = ci(g.f1_known); t2.append(dict(scenario=sc, arm=arm, n=n, f1_known=m, ci_low=lo, ci_high=hi, f1_DDoS=g.f1_DDoS.mean(), f1_DoS=g.f1_DoS.mean(),
                                                          f1_Recon=g.f1_Recon.mean(), benign_misclassified=g.benign_misclassified_closed.mean()))
t2 = pd.DataFrame(t2); t2.to_csv(TAB / "table2_f1_by_scenario_arm.csv", index=False)
cl = ep[ep.scenario == "clean_K4_8x60"]; nc = [c for c in ep.columns if c[:2] in ("F_", "R_") and not c.endswith(("undefined", "finite"))]
t3 = cl.groupby("arm")[nc].mean().T; t3 = pd.concat([t3, cl.groupby("arm")[[c for c in ep.columns if c.endswith("attr_undefined")]].sum().T.rename(index=lambda s: s + "_count")])
t3.to_csv(TAB / "table3_novelty_clean.csv")
fc = [c for c in ep.columns if c.startswith("file__")]
t4 = cl.groupby("arm")[fc].mean().T.rename(index=lambda s: s.replace("file__", "").replace("__recall", "")); t4.to_csv(TAB / "table4_per_file_recall_clean.csv")
t5 = es.groupby(["scenario", "arm"]).f1_known.mean().unstack().join(ep[ep.arm.isin(es.arm.unique()) & ep.scenario.isin(es.scenario.unique())].groupby(["scenario", "arm"]).f1_known.mean().unstack(), lsuffix="_sens34", rsuffix="_primary26")
t5.to_csv(TAB / "table5_sensitivity_f1.csv")
with open(TAB / "tables.md", "w", encoding="utf8") as f:
    for n, t in (("Table 1. X1-X5 (primary: Holm; sensitivity: descriptive)", H[["analysis", "hypothesis", "estimate", "ci95_low", "ci95_high", "p_t_one_sided", "p_holm", "reject_H0_holm_0.05"]]),
                 ("Table 2. Known-family F1 by scenario and arm (primary)", t2), ("Table 3. Novelty endpoints, clean_K4_8x60 (mean over seeds)", t3.reset_index()),
                 ("Table 4. Per-file closed-set recall, clean_K4_8x60", t4.reset_index()), ("Table 5. Sensitivity: f1_known 34 vs 26 features", t5.reset_index())):
        f.write(f"### {n}\n\n{md(t)}\n\n")
print(sorted(p.name for p in FIG.iterdir()))
