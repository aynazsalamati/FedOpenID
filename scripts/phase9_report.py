"""Phase IX F4 tables and figures from the frozen-analysis outputs and the verification files (descriptive layer only;
confirmatory decisions come from scripts/phase9_analyse.py). Two-sided 95% CIs and dz here are descriptive.
  .venv/Scripts/python scripts/phase9_report.py
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]; O = PROJECT / "runs/phase9/main"; T = O / "tables"; F = O / "figures"
T.mkdir(exist_ok=True, parents=True); F.mkdir(exist_ok=True, parents=True)
K = ["Benign", "DDoS", "DoS", "Mirai", "Recon"]; SETS = ["primary_behaviour", "sens_concordant"]
GRID = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]; SAFE = "clean_K4_8x60"
ARMS = ["A0_SC", "A1_Q", "A2_C_avg", "A3_C_GM", "A4_QC_avg", "A5_V2", "B1_GM_orig"]
INK, INK2, BLUE, GRIDC = "#191919", "#666666", "#257de0", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
CONTRASTS = [("Q effect", "A1_Q", "A0_SC"), ("Consistency, aggregate ref.", "A2_C_avg", "A0_SC"), ("Consistency, GM ref.", "A3_C_GM", "A0_SC"),
             ("GM vs aggregate ref. (consistency only)", "A3_C_GM", "A2_C_avg"), ("GM vs aggregate ref. (Q x C)", "A5_V2", "A4_QC_avg"),
             ("Quality given C_avg", "A4_QC_avg", "A2_C_avg"), ("Quality given C_GM", "A5_V2", "A3_C_GM"),
             ("Full V2 vs SC", "A5_V2", "A0_SC"), ("V2 vs original GM", "A5_V2", "B1_GM_orig")]


def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def per_seed(df, met, scs):
    return df[df.scenario.isin(scs)].groupby(["arm", "seed"])[met].mean().unstack(0)


for n in SETS:
    df = pd.read_csv(O / f"endpoints_{n}.csv"); tag = "primary" if n.startswith("primary") else "sensitivity"
    # absolute performance
    rows = []
    for a in ARMS:
        r = dict(arm=a)
        for met, scs, lab in [("F1_all", GRID, "F1_all_grid"), ("F1_attack", GRID, "F1_attack_grid"), ("F1_all", [SAFE], "F1_all_clean")]:
            m, lo, hi = ci(per_seed(df, met, scs)[a]); r.update({lab: m, f"{lab}_lo": lo, f"{lab}_hi": hi})
        for c in K:
            r[f"f1_{c}"] = per_seed(df, f"f1_{c}", GRID)[a].mean()
        rows.append(r)
    ab = pd.DataFrame(rows); ab.to_csv(T / f"absolute_{tag}.csv", index=False)
    # per scenario
    df.pivot_table(index="arm", columns="scenario", values="F1_all", aggfunc="mean").reindex(index=ARMS, columns=GRID + [SAFE]).to_csv(T / f"per_scenario_F1_all_{tag}.csv")
    # component contrasts (descriptive two-sided CI, dz)
    crow = []
    for lab, a, b in CONTRASTS:
        for met, scs in [("F1_all", GRID), ("F1_attack", GRID), ("F1_all", [SAFE])]:
            g = per_seed(df, met, scs); d = (g[a] - g[b]).to_numpy(); m, lo, hi = ci(d)
            crow.append(dict(contrast=lab, a=a, b=b, endpoint=met, scenarios="grid" if scs == GRID else "clean", mean=m, ci_lo=lo, ci_hi=hi,
                             dz=m / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, share_seeds_positive=float((d > 0).mean())))
    cc = pd.DataFrame(crow); cc.to_csv(T / f"component_contrasts_{tag}.csv", index=False)
    # confusion matrices (summed over seeds and grid scenarios) from verification files
    cms = {}
    for f in glob.glob(str(O / "verify/runs/*.json")):
        v = json.loads(Path(f).read_text()); sc, rest = Path(f).stem.split("__", 1); arm = rest.rsplit("__seed", 1)[0]
        if sc in GRID:
            cms[arm] = cms.get(arm, 0) + np.array(v["sets"][n]["confusion"])
    with open(T / f"confusion_grid_{tag}.csv", "w") as fh:
        for a in ARMS:
            if a in cms:
                pd.DataFrame(cms[a], index=[f"true_{c}" for c in K], columns=[f"pred_{c}" for c in K]).assign(arm=a).to_csv(fh)
    # figure 1: absolute F1_all by arm (dot + CI)
    fig, ax = plt.subplots(figsize=(5.2, 2.8)); y = np.arange(len(ARMS))[::-1]
    ax.errorbar(ab.F1_all_grid, y, xerr=[ab.F1_all_grid - ab.F1_all_grid_lo, ab.F1_all_grid_hi - ab.F1_all_grid], fmt="o", color=BLUE, ms=5, lw=2, capsize=0)
    ax.set_yticks(y, ARMS); ax.set_xlabel("F1_all, attack-grid mean (95% CI over 80 seeds)"); ax.grid(axis="x", color=GRIDC); ax.set_axisbelow(True)
    ax.set_title(f"CIC IIoT 2025, {tag} sample", loc="left", color=INK); fig.tight_layout(); fig.savefig(F / f"fig1_absolute_{tag}.png"); plt.close(fig)
    # figure 2: forest plot of component contrasts (F1_all grid)
    s = cc[(cc.endpoint == "F1_all") & (cc.scenarios == "grid")].reset_index(drop=True); y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.errorbar(s["mean"] * 100, y, xerr=[(s["mean"] - s.ci_lo) * 100, (s.ci_hi - s["mean"]) * 100], fmt="o", color=BLUE, ms=5, lw=2, capsize=0)
    ax.axvline(0, color=INK2, lw=1); ax.axvline(1, color=INK2, lw=1, ls=":"); ax.axvline(-1, color=INK2, lw=1, ls=":")
    ax.set_yticks(y, [f"{l}  ({a} − {b})" for l, a, b in zip(s.contrast, s.a, s.b)]); ax.set_xlabel("Δ F1_all (pp), attack-grid mean, 95% CI; dotted = ±1 pp")
    ax.grid(axis="x", color=GRIDC); ax.set_axisbelow(True); fig.suptitle(f"Weighting components, {tag} sample", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(F / f"fig2_components_{tag}.png"); plt.close(fig)
    # figure 3: per-scenario heatmap (sequential, one hue)
    hm = pd.read_csv(T / f"per_scenario_F1_all_{tag}.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6.4, 2.9)); im = ax.imshow(hm.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=35, ha="right"); ax.set_yticks(range(hm.shape[0]), hm.index)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm.iat[i, j]; ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white" if v > np.nanmean(hm.to_numpy()) + .5 * np.nanstd(hm.to_numpy()) else INK)
    ax.set_title(f"Mean F1_all by scenario and arm, {tag} sample", loc="left", color=INK); fig.colorbar(im, ax=ax, fraction=.03); fig.tight_layout()
    fig.savefig(F / f"fig3_scenarios_{tag}.png"); plt.close(fig)
    # figure 4: capture-level d_j, faceted by family
    pc = pd.read_csv(O / f"analysis_{n}/per_capture_acc_by_arm.csv", index_col=0)
    fam = lambda c: "DDoS" if c.startswith("DDOS-") else "DoS" if c.startswith("DOS-") else "Mirai" if c.startswith("MALWARE") else "Recon"
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (t, a, b) in zip(axs, [("C1", "A5_V2", "A0_SC"), ("C2", "A5_V2", "A3_C_GM"), ("C3", "A5_V2", "B1_GM_orig")]):
        d = (pc[a] - pc[b]) * 100; fams = ["DDoS", "DoS", "Recon", "Mirai"]
        for i, f in enumerate(fams):
            v = d[[fam(c) == f for c in d.index]]; ax.scatter(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v, s=10, color=BLUE, alpha=.8, edgecolor="white", lw=.4)
        ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(4), fams); ax.set_title(f"{t}: {a} − {b}", loc="left", fontsize=8, color=INK); ax.grid(axis="y", color=GRIDC); ax.set_axisbelow(True)
    axs[0].set_ylabel("d_j (pp), per attack capture"); fig.tight_layout(); fig.savefig(F / f"fig4_capture_level_{tag}.png"); plt.close(fig)
    # figure 5: row-normalised confusion, SC vs V2 vs GM_orig
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for ax, a in zip(axs, ["A0_SC", "A5_V2", "B1_GM_orig"]):
        cm = cms[a] / cms[a].sum(1, keepdims=True); ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > .6 else INK)
        ax.set_xticks(range(5), K, rotation=35, ha="right"); ax.set_yticks(range(5), K); ax.set_title(a, loc="left", fontsize=8, color=INK)
    axs[0].set_ylabel("true class"); fig.supxlabel("predicted class (row-normalised; summed over seeds and attack scenarios)", fontsize=8)
    fig.tight_layout(); fig.savefig(F / f"fig5_confusion_{tag}.png"); plt.close(fig)
print("tables:", sorted(p.name for p in T.iterdir())); print("figures:", sorted(p.name for p in F.iterdir()))
