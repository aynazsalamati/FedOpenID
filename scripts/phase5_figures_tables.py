"""Phase V publication figures (PNG 300 dpi + PDF) and tables (CSV + Markdown) from the confirmation outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
P = json.loads((PROJECT / "FINAL_CONFIRMATION_PLAN.json").read_text()); M = P["modes"]["confirm"]
O = PROJECT / M["output_dir"]; FIG = O / "figures"; TAB = O / "tables"; FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
ARMS = list(P["arms"]); SC = list(P["scenarios"])
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # validated categorical order (slots 1-7)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300})
ep = pd.read_csv(O / "endpoints_per_run.csv"); H = pd.read_csv(PROJECT / "HYPOTHESIS_TEST_RESULTS.csv")


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan, np.nan, len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return v.mean(), v.mean() - h, v.mean() + h, len(v)


def md(t):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n" + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------- Figure 1: primary hypotheses (estimate, 95% CI, null / margin)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1.4, 1]))
for ax, ids, xl in ((axs[0], ["H1", "H2", "H3"], "Paired difference in reserved DDoS/Recon macro-F1"), (axs[1], ["H4", "H5"], "Rate (federated pipeline F, V2)")):
    for i, hid in enumerate(ids):
        r = H[H.hypothesis == hid].iloc[0]; y = len(ids) - 1 - i
        ax.plot([r.ci95_low, r.ci95_high], [y, y], color=SERIES[0], lw=2, solid_capstyle="round")
        ax.plot(r.estimate, y, "o", ms=8, color=SERIES[0], mec="white", mew=2)
        ax.plot([r.null_value] * 2, [y - .2, y + .2], color=INK, lw=1.2, ls=(0, (3, 2)))
        lab = f"{hid}  {'reject H0' if r['reject_H0_holm_0.05'] else 'not rejected'} (Holm p={r.p_holm:.3g})"
        ax.text(1.0, y + .42, lab, transform=ax.get_yaxis_transform(), ha="right", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids[::-1]); ax.set_xlabel(xl); ax.set_ylim(-.5, len(ids) - .2); ax.grid(axis="y", visible=False)
axs[0].set_title("Dashed: null value (H1: non-inferiority margin −0.02)", fontsize=7.5, color=INK2, loc="left")
save(fig, "fig1_primary_hypotheses")

# ---------------- Figure 2: f1_dr by scenario and arm (mean, 95% CI over 20 seeds)
fig, ax = plt.subplots(figsize=(7.2, 5.2)); off = np.linspace(-.33, .33, len(ARMS))
for j, arm in enumerate(ARMS):
    for i, sc in enumerate(SC):
        v = ep[(ep.scenario == sc) & (ep.arm == arm)].f1_dr
        if len(v):
            m, lo, hi, _ = ci(v); y = len(SC) - 1 - i + off[j]
            ax.plot([lo, hi], [y, y], color=SERIES[j], lw=1.5); ax.plot(m, y, "o", ms=4.5, color=SERIES[j], mec="white", mew=.8, label=arm if i == 0 else None)
ax.set_yticks(range(len(SC))); ax.set_yticklabels(SC[::-1]); ax.set_xlabel("Reserved DDoS/Recon macro-F1 (mean, 95% CI over 20 training seeds)")
ax.grid(axis="y", visible=False); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.45, 1.1), handletextpad=.2, columnspacing=1)
save(fig, "fig2_f1_by_scenario_arm")

# ---------------- Figure 3: per-capture results, clean_K4_8x60, V2 (seed dots + mean)
caps = M["evaluation_groups"]; v2 = ep[(ep.scenario == "clean_K4_8x60") & (ep.arm == "V2")]
mets = [("Closed-set recall", "recall"), ("Novelty rate, F", "F_novel_rate"), ("Novelty rate, R", "R_novel_rate")]
fig, ax = plt.subplots(figsize=(7.2, 2.8)); w = .26
for k, (lab, mt) in enumerate(mets):
    for i, c in enumerate(caps):
        col = f"cap__{c}__{mt}" if not (c == "Benign_Final" and mt == "recall") else None
        if col is None:
            col = f"cap__{c}__misclassified"; vals = 1 - v2[col]  # Benign: 1 - misclassification = closed-set recall
        else:
            vals = v2[col]
        x = i + (k - 1) * w; ax.bar(x, vals.mean(), w * .92, color=SERIES[k], label=lab if i == 0 else None)
        ax.plot(np.full(len(vals), x) + np.random.default_rng(i * 7 + k).uniform(-w / 4, w / 4, len(vals)), vals, ".", ms=3, color=INK, alpha=.55)
ax.set_xticks(range(len(caps))); ax.set_xticklabels([c.replace("Benign_Final", "Benign segment\n(non-independent)").replace("DDoS-", "DDoS-\n").replace("Recon-", "Recon-\n") for c in caps]); ax.set_ylim(0, 1.05)
ax.set_ylabel("Rate (dots: 20 training seeds)"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.16)); ax.grid(axis="x", visible=False)
save(fig, "fig3_per_capture_clean_V2")

# ---------------- Tables
t1 = H[["hypothesis", "statement", "estimate", "ci95_low", "ci95_high", "p_t_one_sided", "p_signflip_one_sided", "p_holm", "reject_H0_holm_0.05", "seeds_favouring_alternative"]]
t1.to_csv(TAB / "table1_primary.csv", index=False)
rows = []
for sc in SC:
    for arm in ARMS:
        g = ep[(ep.scenario == sc) & (ep.arm == arm)]
        if len(g):
            m, lo, hi, n = ci(g.f1_dr); rows.append(dict(scenario=sc, arm=arm, n=n, f1_dr=m, ci_low=lo, ci_high=hi, f1_DDoS=g.f1_DDoS.mean(), f1_Recon=g.f1_Recon.mean(),
                                                         captured_seeds=int(g.capture.fillna(False).astype(bool).sum()) if "capture" in g and P["scenarios"][sc]["attackers"] else None))
t2 = pd.DataFrame(rows); t2.to_csv(TAB / "table2_f1_by_scenario_arm.csv", index=False)
pc = []
for arm in ARMS:
    g = ep[(ep.scenario == "clean_K4_8x60") & (ep.arm == arm)]
    for c in caps:
        for mt in [x for x in ["recall", "f1", "misclassified", "F_novel_rate", "R_novel_rate"] if f"cap__{c}__{x}" in g]:
            for suf in ("", "_nooverlap"):
                col = f"cap__{c}__{mt}{suf}"
                if col in g and g[col].notna().any():
                    m, lo, hi, n = ci(g[col]); pc.append(dict(arm=arm, capture=c, metric=mt + suf, n_rows=int(g[f"cap__{c}__n{suf}"].iloc[0]), seeds=n, mean=m, ci_low=lo, ci_high=hi, sd_over_seeds=g[col].std()))
t3 = pd.DataFrame(pc); t3.to_csv(TAB / "table3_per_capture_clean.csv", index=False)
sec = [c for c in ep.columns if c[:2] in ("F_", "R_") and not c.endswith(("undefined", "finite"))]
t4 = ep[ep.scenario == "clean_K4_8x60"].groupby("arm")[sec].mean().T; und = ep[ep.scenario == "clean_K4_8x60"].groupby("arm")[[c for c in ep.columns if c.endswith("attr_undefined")]].sum().T
pd.concat([t4, und.rename(index=lambda s: s + "_count")]).to_csv(TAB / "table4_novelty_secondary_clean.csv")
with open(TAB / "tables.md", "w", encoding="utf8") as f:
    for name, t in (("Table 1. Primary hypotheses (Holm over H1-H5)", t1), ("Table 2. Reserved DDoS/Recon macro-F1 by scenario and arm", t2),
                    ("Table 3. Per-capture results, clean_K4_8x60", t3), ("Table 4. Novelty endpoints, clean_K4_8x60 (means over seeds)", pd.concat([t4, und.rename(index=lambda s: s + "_count")]).reset_index())):
        f.write(f"### {name}\n\n{md(t)}\n\n")
print("figures:", sorted(p.name for p in FIG.iterdir()))
