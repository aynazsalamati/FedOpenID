"""Phase XI post-hoc figures from results/phase11_posthoc (read-only inputs). Labelled POST-HOC."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "results", "phase11_posthoc")
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
COL = {"A0_SC": "#257de0", "A2_C_avg": "#f47230", "A5_V2": "#00b894"}
LAB = {"A0_SC": "SC", "A2_C_avg": "C_avg", "A5_V2": "V2"}
SC = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

S = pd.read_csv(os.path.join(P, "diagnostics_summary_ci.csv"))
D = pd.read_csv(os.path.join(P, "diagnostics_per_run.csv"))

# fig6: residual attacker weight vs sample-count share, 95% CI over 80 seeds
fig, ax = plt.subplots(figsize=(7.0, 3.0))
x = np.arange(len(SC)); off = {"A0_SC": -0.22, "A2_C_avg": 0.0, "A5_V2": 0.22}
for a in COL:
    s = S[(S.arm == a)].set_index("scenario").loc[SC]
    ax.bar(x + off[a], s.attacker_weight_share, width=0.2, color=COL[a], label=LAB[a], edgecolor="white", lw=1)
    ax.errorbar(x + off[a], s.attacker_weight_share, yerr=[s.attacker_weight_share - s.attacker_weight_share_lo,
                s.attacker_weight_share_hi - s.attacker_weight_share], fmt="none", ecolor=INK, lw=1)
pi = S[S.arm == "A0_SC"].set_index("scenario").loc[SC].attacker_pi_share
ax.scatter(x, 0.2 * pi, marker="_", s=260, color=INK, zorder=5, label="ξπ floor alone")
ax.set_xticks(x, [s.replace("of8_x3", "of8").replace("_K4", "") for s in SC]); ax.set_ylabel("attacker share of weight")
ax.grid(axis="y", color=GRIDC); ax.set_axisbelow(True); ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
fig.suptitle("Post-hoc: residual attacker weight (mean over rounds; 95% CI, 80 seeds)", x=0.01, ha="left", color=INK, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(P, "fig6_residual_attacker_weight.png")); plt.close(fig)

# fig7: per-run association, F1_all vs attacker weight, small multiples by scenario
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
for ax, sc in zip(axes, ["rev_x3_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3"]):
    for a in COL:
        d = D[(D.scenario == sc) & (D.arm == a)]
        ax.scatter(d.attacker_weight_share, d.F1_all, s=9, color=COL[a], alpha=0.7, edgecolor="white", lw=0.3, label=LAB[a])
    ax.set_title(sc.replace("of8_x3", "of8").replace("_K4", ""), loc="left", fontsize=8, color=INK)
    ax.grid(color=GRIDC); ax.set_axisbelow(True); ax.set_xlabel("attacker weight", fontsize=8)
axes[0].set_ylabel("F1_all"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc="upper right")
fig.suptitle("Post-hoc association across runs (observational, not causal)", x=0.01, ha="left", color=INK, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(P, "fig7_weight_vs_F1.png")); plt.close(fig)
print("figures written")
