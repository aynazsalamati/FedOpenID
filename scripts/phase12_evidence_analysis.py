"""Phase XII (evidence package): supplementary tables and figures built ONLY from existing verified result files.

No training, scoring, tuning or test-data access. Inputs are frozen CSVs (Phases V, VI, IX) and Phase XI post-hoc CSVs.
Outputs: results/phase12_evidence/{tables,figures}/ . Every output is DESCRIPTIVE; comparisons not pre-specified in a
plan are labelled post-hoc/descriptive in the file names' companion catalogue (FIGURE_CATALOG.md in the package).

    .venv/Scripts/python.exe scripts/phase12_evidence_analysis.py
"""
import os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "results", "phase12_evidence"); TD = os.path.join(OUT, "tables"); FD = os.path.join(OUT, "figures")
os.makedirs(TD, exist_ok=True); os.makedirs(FD, exist_ok=True)
INK, INK2, GRIDC, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3 (dataviz reference palette)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
GRID = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]
ARMS9 = ["A0_SC", "A1_Q", "A2_C_avg", "A3_C_GM", "A4_QC_avg", "A5_V2", "B1_GM_orig"]
LAB9 = {"A0_SC": "SC", "A1_Q": "Q", "A2_C_avg": "C_avg", "A3_C_GM": "C_GM", "A4_QC_avg": "QC_avg", "A5_V2": "V2", "B1_GM_orig": "GM_orig"}


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FD, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def tci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return m, m - h, m + h


# ---------- 1. cross-dataset comparison (same V2 / GM / SC_clipmedian flags in Phases V, VI, IX) ----------
def cross_dataset():
    v = pd.read_csv(os.path.join(R, "CONFIRMATORY_RESULTS_PER_SEED.csv"), usecols=["scenario", "arm", "seed", "f1_dr"]).rename(columns={"f1_dr": "y"})
    x = pd.read_csv(os.path.join(R, "EXTERNAL_RESULTS_PER_SEED.csv"), usecols=["analysis", "scenario", "arm", "seed", "f1_known"])
    x = x[x.analysis == "external"].drop(columns="analysis").rename(columns={"f1_known": "y"})
    n = pd.read_csv(os.path.join(R, "results", "phase9", "endpoints_primary_behaviour.csv"), usecols=["scenario", "arm", "seed", "F1_all"]).rename(columns={"F1_all": "y"})
    n["arm"] = n.arm.map({"A5_V2": "V2", "B1_GM_orig": "RA_geomedian", "A0_SC": "SC_clipmedian"})
    sets = [("Phase V: CICIoT2023 in-domain (reserved DDoS/Recon macro-F1, f1_dr)", "V", v),
            ("Phase VI: CICIoT2023 -> CICIoMT2024 (known-family macro-F1, f1_known; 26 features)", "VI", x),
            ("Phase IX: CICIoT2023 -> CIC IIoT 2025 (macro-F1 over 5 classes, F1_all)", "IX", n)]
    rows = []
    for title, ph, d in sets:
        d = d[d.arm.isin(["V2", "RA_geomedian", "SC_clipmedian"])]
        for cond, scs in (("attack grid (7 scenarios)", GRID), ("clean_K4_8x60", ["clean_K4_8x60"])):
            g = d[d.scenario.isin(scs)].groupby(["arm", "seed"]).y.mean().unstack(0)
            for arm in ["SC_clipmedian", "V2", "RA_geomedian"]:
                m, lo, hi = tci(g[arm]); rows.append(dict(phase=ph, dataset=title, condition=cond, arm=arm, n_seeds=len(g), mean=m, ci_lo=lo, ci_hi=hi))
            for a, b in (("V2", "RA_geomedian"), ("V2", "SC_clipmedian")):
                dd = g[a] - g[b]; m, lo, hi = tci(dd)
                rows.append(dict(phase=ph, dataset=title, condition=cond, arm=f"{a} - {b}", n_seeds=len(g), mean=m, ci_lo=lo, ci_hi=hi,
                                 share_seeds_positive=float((dd > 0).mean())))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(TD, "T_cross_dataset_V2_GM_SC.csv"), index=False)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
    for ax, (title, ph, _) in zip(axes, sets):
        for j, cond in enumerate(["clean_K4_8x60", "attack grid (7 scenarios)"]):
            for i, (arm, col) in enumerate((("SC_clipmedian", C1), ("V2", C2), ("RA_geomedian", C3))):
                r = T[(T.phase == ph) & (T.condition == cond) & (T.arm == arm)].iloc[0]
                xx = j + (i - 1) * 0.24
                ax.bar(xx, r["mean"], 0.22, color=col, edgecolor=SURF, lw=1, label={"SC_clipmedian": "SC (clip median)", "V2": "V2", "RA_geomedian": "GM"}[arm] if j == 0 else None)
                ax.errorbar(xx, r["mean"], yerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], color=INK, lw=1)
        ax.set_xticks([0, 1], ["clean", "attack grid"]); ax.set_title(f"Phase {ph}", loc="left", fontsize=9, color=INK)
        ax.set_ylabel({"V": "f1_dr", "VI": "f1_known", "IX": "F1_all"}[ph]); ax.grid(axis="y", color=GRIDC); ax.set_axisbelow(True); ax.set_ylim(0, 1.0)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle("Same V2, GM and SC configurations across three test settings (95% CI over seeds; endpoints differ by phase)",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "cross_dataset_V2_vs_GM_vs_SC")
    return T


# ---------- 2. Phase IX clean vs attacked, per-scenario, per-class ----------
def phase9():
    E = pd.read_csv(os.path.join(R, "results", "phase9", "endpoints_primary_behaviour.csv"))
    rows = []
    for arm in ARMS9:
        for sc in GRID + ["clean_K4_8x60"]:
            m, lo, hi = tci(E[(E.arm == arm) & (E.scenario == sc)].F1_all); rows.append(dict(arm=arm, scenario=sc, F1_all=m, ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(TD, "T_phase9_F1_all_by_scenario_arm_CI.csv"), index=False)
    # clean vs attacked
    A = pd.read_csv(os.path.join(R, "results", "phase9", "tables", "absolute_primary.csv")).set_index("arm").loc[ARMS9]
    fig, ax = plt.subplots(figsize=(6.6, 3.0)); y = np.arange(len(ARMS9))
    for k, (col, lab, c) in enumerate((("F1_all_clean", "clean", C1), ("F1_all_grid", "attack-grid mean", C2))):
        ax.errorbar(A[col], y + (k - .5) * .25, xerr=[A[col] - A[col + "_lo"], A[col + "_hi"] - A[col]], fmt="o", ms=5, color=c, lw=1.5, label=lab)
    ax.set_yticks(y, [LAB9[a] for a in ARMS9]); ax.invert_yaxis(); ax.set_xlabel("F1_all (95% CI over 80 seeds)"); ax.grid(axis="x", color=GRIDC)
    ax.legend(frameon=False, fontsize=8, loc="center"); ax.set_axisbelow(True)
    ax.set_title("Phase IX: clean versus attacked transfer performance by arm (primary sample)", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "phase9_clean_vs_attacked_by_arm")
    # per-scenario small multiples
    fig, axes = plt.subplots(2, 4, figsize=(8.8, 4.4), sharex=True)
    for ax, sc in zip(axes.flat, GRID + ["clean_K4_8x60"]):
        s = S[S.scenario == sc].set_index("arm").loc[ARMS9]; yy = np.arange(len(ARMS9))
        ax.errorbar(s.F1_all, yy, xerr=[s.F1_all - s.ci_lo, s.ci_hi - s.F1_all], fmt="o", ms=4, color=C1, lw=1.2)
        ax.set_yticks(yy, [LAB9[a] for a in ARMS9], fontsize=7); ax.invert_yaxis(); ax.set_title(sc, loc="left", fontsize=8, color=INK)
        ax.grid(axis="x", color=GRIDC); ax.set_axisbelow(True)
    for ax in axes[1]: ax.set_xlabel("F1_all")
    fig.suptitle("Phase IX: F1_all by attack scenario and arm (95% CI over 80 seeds; primary sample)", x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "phase9_F1_by_attack_scenario")
    # per-class clean vs grid
    pc = []
    for arm in ARMS9:
        for cond, scs in (("clean", ["clean_K4_8x60"]), ("attack grid", GRID)):
            e = E[(E.arm == arm) & E.scenario.isin(scs)]
            pc.append(dict(arm=arm, condition=cond, **{c: e[f"f1_{c}"].mean() for c in ["Benign", "DDoS", "DoS", "Mirai", "Recon"]}))
    P = pd.DataFrame(pc); P.to_csv(os.path.join(TD, "T_phase9_per_class_F1_clean_vs_attack.csv"), index=False)
    fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.8), sharey=True)
    for ax, c in zip(axes, ["Benign", "DDoS", "DoS", "Mirai", "Recon"]):
        for k, (cond, col) in enumerate((("clean", C1), ("attack grid", C2))):
            p = P[P.condition == cond].set_index("arm").loc[ARMS9]
            ax.barh(np.arange(7) + (k - .5) * .38, p[c], .36, color=col, edgecolor=SURF, label=cond)
        ax.set_title(c, loc="left", fontsize=8.5, color=INK); ax.set_xlim(0, 1); ax.grid(axis="x", color=GRIDC); ax.set_axisbelow(True)
    axes[0].set_yticks(range(7), [LAB9[a] for a in ARMS9]); axes[0].invert_yaxis(); h, l = axes[0].get_legend_handles_labels(); axes[3].legend(h[:2], l[:2], frameon=False, fontsize=7.5, loc="center right")
    fig.suptitle("Phase IX: per-class F1, clean versus attack-grid mean (80 seeds; primary sample)", x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "phase9_per_class_F1_clean_vs_attacked")


# ---------- 3. effect sizes and primary vs sensitivity ----------
def effects():
    C = pd.read_csv(os.path.join(R, "results", "phase9", "tables", "component_contrasts_primary.csv"))
    c = C[(C.endpoint == "F1_all") & (C.scenarios == "grid")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(c) + 0.9)); y = np.arange(len(c))
    ax.scatter(c.dz, y, color=C1, s=28, zorder=3); ax.axvline(0, color=INK2, lw=1)
    for v in (0.2, 0.5, 0.8): ax.axvline(v, color=GRIDC, lw=1, ls=":"); ax.axvline(-v, color=GRIDC, lw=1, ls=":")
    ax.set_yticks(y, [f"{r.contrast}  ({r.a} − {r.b})" for r in c.itertuples()], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("paired effect size d_z (mean / SD of seed-level differences), F1_all attack grid")
    ax.set_title("Phase IX: standardized effect sizes of component contrasts (descriptive)", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "phase9_component_effect_sizes_dz")
    c.to_csv(os.path.join(TD, "T_phase9_component_effect_sizes_grid.csv"), index=False)
    p = pd.read_csv(os.path.join(R, "results", "phase9", "analysis_primary_behaviour", "seed_level_results.csv"))
    s = pd.read_csv(os.path.join(R, "results", "phase9", "analysis_sens_concordant", "seed_level_results.csv"))
    m = p[["test", "contrast", "endpoint", "margin", "mean_diff", "one_sided_95_lcb", "p_holm", "reject"]].merge(
        s[["test", "mean_diff", "one_sided_95_lcb", "p_holm", "reject"]], on="test", suffixes=("_primary", "_sensitivity"))
    m.to_csv(os.path.join(TD, "T_phase9_hypotheses_primary_vs_sensitivity.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.2)); y = np.arange(len(m))
    ax.scatter(m.mean_diff_primary * 100, y - .12, color=C1, s=26, label="primary (behaviour labels)")
    ax.scatter(m.mean_diff_sensitivity * 100, y + .12, color=C2, s=26, marker="D", label="sensitivity (capture-concordant)")
    for r, yy in zip(m.itertuples(), y):
        ax.plot([r.one_sided_95_lcb_primary * 100, r.mean_diff_primary * 100], [yy - .12] * 2, color=C1, lw=1.2)
        ax.plot([r.one_sided_95_lcb_sensitivity * 100, r.mean_diff_sensitivity * 100], [yy + .12] * 2, color=C2, lw=1.2)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks(y, [f"{t}: {c}" for t, c in zip(m.test, m.contrast)], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("mean seed-level difference (pp); line to one-sided 95% lower bound"); ax.grid(axis="x", color=GRIDC); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Phase IX: confirmatory contrasts, primary vs sensitivity sample", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "phase9_hypotheses_primary_vs_sensitivity")


# ---------- 4. detection vs exclusion (post-hoc) ----------
def diagnostics():
    D = pd.read_csv(os.path.join(R, "results", "phase11_posthoc", "diagnostics_per_run.csv"))
    A = D[D.scenario != "clean_K4_8x60"]; arms = (("A0_SC", "SC", C1), ("A2_C_avg", "C_avg", C2), ("A5_V2", "V2", C3))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    ax = axes[0]
    for arm, lab, col in arms:
        a = A[A.arm == arm]; ax.scatter(a.auroc_cos + np.random.default_rng(1).uniform(-.008, .008, len(a)), a.attacker_weight_share, s=7, alpha=.55,
                                        color=col, edgecolor="none", label=lab)
    ax.axhline(0, color=INK2, lw=1); ax.set_xlabel("detection AUROC of cosine-to-reference (per run)"); ax.set_ylabel("attacker share of aggregation weight")
    ax.grid(color=GRIDC); ax.set_axisbelow(True); lg = ax.legend(frameon=False, fontsize=7.5, loc="upper center", markerscale=3)
    [h.set_alpha(1) for h in lg.legend_handles]
    ax.set_title("Perfect detection (AUROC = 1) still leaves weight", loc="left", fontsize=8.5, color=INK)
    ax = axes[1]; scs = GRID[:1] + GRID[3:]
    pos = np.arange(len(scs))
    for k, (arm, lab, col) in enumerate(arms):
        data = [A[(A.arm == arm) & (A.scenario == s)].attacker_weight_share.values for s in scs]
        bp = ax.boxplot(data, positions=pos + (k - 1) * .26, widths=.22, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1))
        for b in bp["boxes"]: b.set(facecolor=col, edgecolor=SURF)
        for w in bp["whiskers"] + bp["caps"]: w.set(color=INK2, lw=.8)
    ax.set_xticks(pos, [s.replace("of8_x3", "of8").replace("_K4", "") for s in scs]); ax.set_ylabel("attacker share of weight (per run)")
    ax.grid(axis="y", color=GRIDC); ax.set_axisbelow(True); ax.set_title("Distribution over 80 seeds", loc="left", fontsize=8.5, color=INK)
    fig.suptitle("Post-hoc: detection versus exclusion (Phase IX weight logs; rev_x3/x5 identical to rev_x1 pattern, omitted)",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(); save(fig, "posthoc_detection_vs_exclusion")


# ---------- 5. methodology diagrams ----------
def box(ax, x, y, w, h, text, fc="#eef5fd"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=INK2, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=INK, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))


def diagrams():
    fig, ax = plt.subplots(figsize=(8.8, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    box(ax, 0.1, 2.4, 2.0, 1.3, "Training data\nIoT-PRISM v1.3\nCICIoT2023 rebuild;\nfrozen grouped roles;\n80 features")
    box(ax, 2.5, 2.4, 2.0, 1.3, "Federated clients\nK = 4 or 8,\nlabel-skewed;\n8 scenarios: clean +\nsign/scale attacks")
    box(ax, 4.9, 2.4, 2.3, 1.3, "Aggregation arms (7)\nSC, Q, C_avg, C_GM,\nQC_avg, V2 (factorial)\nGM_orig (baseline)")
    box(ax, 7.6, 2.4, 2.3, 1.3, "Test: CIC IIoT 2025\n(never examined before)\nbehaviour-label sample;\nconcordant sensitivity", fc="#fdf0e9")
    for x in (2.1, 4.5, 7.2): arrow(ax, x, 3.05, x + 0.4, 3.05)
    box(ax, 0.1, 0.3, 3.0, 1.4, "Frozen before test access\nplan SHA-256 47c08635...\nleakage + label audits;\nrunner lock; rehearsal\non development data", fc="#f4f4f4")
    box(ax, 3.5, 0.3, 3.0, 1.4, "4,480 runs\n(80 seeds x 7 arms\nx 8 scenarios);\nindependent recomputation\n(max diff 0.0)", fc="#f4f4f4")
    box(ax, 6.9, 0.3, 3.0, 1.4, "Inference\nseed level: t + sign-flip,\nHolm (P1, S1-S8)\ncapture level: Wilcoxon,\n73 captures (C1-C3)", fc="#f4f4f4")
    arrow(ax, 3.1, 1.0, 3.5, 1.0); arrow(ax, 6.5, 1.0, 6.9, 1.0); arrow(ax, 8.75, 2.4, 8.75, 1.7)
    ax.set_title("Phase IX evaluation design (CICIoT2023 -> CIC IIoT 2025)", loc="left", fontsize=10, color=INK)
    save(fig, "methodology_phase9_design")
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    steps = ["1. Client updates\nu_k = theta_k - theta\nattackers: u_k <- s * u_k,\ns in {-1, -3, -5}",
             "2. Median-norm clipping\nrho = median_k ||u_k||\nu~_k = u_k min(1, rho/||u_k||)",
             "3. Reference z\nV2: GM of clipped updates,\nsmoothed by EMA\n(C_avg: previous aggregate)",
             "4. Scores\nq_k = 0.1 + 0.9 (1 + cos(u~_k, z))/2\nr_k = EMA of local\nvalidation macro-F1",
             "5. Weights\na_k = pi_k ((eps + r_k) q_k)^nu\nw_k = 0.8 a_k / sum a + 0.2 pi_k",
             "6. Aggregate\nDelta = sum_k w_k u~_k\ntheta <- theta + Delta"]
    for i, s in enumerate(steps):
        r, c = divmod(i, 3); x = 0.2 + c * 3.3; y = 3.0 - r * 2.0
        box(ax, x, y, 2.9, 1.6, s, fc="#fdf0e9" if i == 5 else "#eef5fd")
        if c: arrow(ax, x - 0.4, y + 0.8, x, y + 0.8)
    arrow(ax, 8.9, 3.0, 0.9, 2.6)
    ax.text(0.2, 0.35, "Floors: q_k >= 0.1 and w_k >= 0.2 pi_k, so an attacker's weight cannot reach zero, even with perfect detection.\n"
                       "GM_orig instead returns argmin_z sum_k ||u_k - z|| (implicit weights proportional to 1/||u_k - z||).",
            fontsize=7.6, color=INK)
    ax.set_title("FedOpenID V2 trust-weighted aggregation (identical configuration in Phases V, VI and IX)", loc="left", fontsize=10, color=INK)
    save(fig, "methodology_V2_aggregation_pipeline")


if __name__ == "__main__":
    T = cross_dataset(); phase9(); effects(); diagnostics(); diagrams()
    pd.set_option("display.width", 220); print(T.round(4).to_string(index=False))
