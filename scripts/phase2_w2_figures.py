"""Figures for the W-2 diagnostics, read from runs/phase2/w2_diagnostics (no recomputation)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pandas as pd
D = Path(__file__).resolve().parents[1] / "runs/phase2/w2_diagnostics"; F = D / "figures"; F.mkdir(exist_ok=True)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
g = pd.read_csv(D / "w2_vector_grid_summary.csv"); g = g[(g.K == 4) & (g.attack_start == 0)]
order = ["original", "leave_one_out", "coord_median", "geometric_median", "robust_temporal", "norm_aware", "clip_before_median_radius"]
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, (col, lab) in zip(axs, (("attacker_weight_ratio", "Attacker weight / sample-count weight"), ("cos_agg_true", "cos(aggregate, honest mean direction)"), ("capture_rate", "Fraction of runs with captured reference"))):
    for i, v in enumerate(order):
        x = g[g.variant == v].sort_values("attack_scale"); ax.plot(x.attack_scale, x[col], marker="o", ms=4, lw=2.4 if v == "original" else 1.6, color=COL[i], label=v)
    ax.set_xscale("log"); ax.set_xticks([.3, .5, 1, 1.5, 2, 3, 5]); ax.set_xticklabels(["0.3", "0.5", "1", "1.5", "2", "3", "5"]); ax.minorticks_off(); ax.set_xlabel("Attacker scale s (update = -s × honest-like update)"); ax.set_title(lab, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color="#ececec", lw=.6)
axs[0].axhline(1, color="#6b6b6b", lw=1, ls="--"); axs[0].legend(frameon=False, fontsize=7)
fig.suptitle("W-2 controlled vector simulation: K=4, one sign-reversed client from round 0, 20 replicates (only 'original' is the implemented rule)", fontsize=9)
fig.tight_layout(); fig.savefig(F / "w2_vector_simulation.png", dpi=160); plt.close(fig)
e = pd.read_csv(D / "w2_engine_synthetic_summary.csv").sort_values("update_scale")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (a, b, lab) in zip(axs, (("attacker_consistency", "honest_consistency", "Consistency q"), ("attacker_cos", "honest_cos", "Cosine to reference"))):
    ax.plot(e.update_scale, e[a], marker="o", color=COL[7], lw=2, label="client 0 (scaled)"); ax.plot(e.update_scale, e[b], marker="o", color=COL[0], lw=2, label="honest clients")
    ax.set_xlabel("update_scale of client 0 (unchanged engine, synthetic data, 10 seeds)"); ax.set_title(lab, fontsize=9); ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color="#ececec", lw=.6)
fig.tight_layout(); fig.savefig(F / "w2_engine_synthetic.png", dpi=160); plt.close(fig)
