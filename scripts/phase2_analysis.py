"""Phase II Sections 7 and 9: collect, verify, analyse and plot the frozen 10-seed experiments.

    .venv\\Scripts\\python.exe scripts/phase2_analysis.py --exp runs/phase2/experiments --out runs/phase2/analysis

Writes the result CSVs to the project root, detailed tables to --out and figures to --out/figures.
Every number comes from the saved run outputs; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from recompute_metrics import recompute  # noqa: E402

PLAN = json.loads((PROJECT / "configs/experiment_plan_10seed.json").read_text())
PRIMARY = "known_macro_f1_before_rejection"
POST = ["known_accuracy_after_rejection", "accepted_known_accuracy", "open_set_macro_f1", "open_set_balanced_accuracy", "known_rejection_rate"]
UNK = ["unknown_auroc", "unknown_auprc", "unknown_recall", "unknown_f1", "fpr95", "benign_false_alarm_rate"]
CLOSED = ["known_accuracy", "closed_set_balanced_accuracy"]
ENDPOINTS = [PRIMARY] + CLOSED + POST + UNK
FED = ["fed_full", "fed_sample_count", "fed_no_quality", "fed_no_consistency", "fed_no_shift", "fed_fedavg"]
SEEDS = PLAN["seeds"]["values"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- collect
def parse(d: Path, exp: Path):
    rel = d.relative_to(exp).parts
    name = rel[-1]
    m = re.match(r"(?P<method>[a-z0-9_]+?)(?P<ko>__known_only)?__seed(?P<seed>\d+)(?P<rs>__softmax_rescored)?$", name)
    if not m or name.startswith("VERIFY"):
        return None
    track = {"track_A": "A", "track_B": "B", "track_C": "C", "baselines": "baseline"}[rel[0]]
    part = int(rel[1][1:]) / 100 if track == "C" else 1.0
    return dict(track=track, participation=part, method=m["method"], known_only=bool(m["ko"]), seed=int(m["seed"]), rescored=bool(m["rs"]))


def collect(exp: Path):
    rows = []
    for mj in sorted(exp.rglob("metrics.json")):
        d = mj.parent; info = parse(d, exp)
        if info is None:
            continue
        met = json.loads(mj.read_text())
        info["score_mode"] = met.get("score_mode") or "softmax"
        if info["known_only"]:
            info["score_mode"] = "none (known-only)"
        src = Path(met["rescored_from"]) if info["rescored"] else d
        rr = json.loads((src / "run_record.json").read_text()) if (src / "run_record.json").exists() else {}
        res = json.loads((src / "resource_measurements.json").read_text()) if (src / "resource_measurements.json").exists() else {}
        comm = res.get("communication_totals", {})
        info.update(run_dir=str(d.relative_to(PROJECT)), checkpoint_dir=str(src.relative_to(PROJECT)) if src.is_relative_to(PROJECT) else str(src),
                    runtime_seconds=rr.get("runtime_seconds"), upload_received_bytes=comm.get("upload_received_bytes"),
                    download_model_bytes=comm.get("download_model_bytes"), post_round_broadcast_bytes=comm.get("post_round_broadcast_bytes"),
                    prototype_bytes=(comm.get("prototype_stat_upload_bytes", 0) or 0) + (comm.get("prototype_broadcast_bytes", 0) or 0) if comm else None)
        info.update({k: met.get(k) for k in ENDPOINTS + ["n_known", "n_unknown", "unknown_prevalence"]})
        rows.append(info)
    df = pd.DataFrame(rows)
    # budget-independent baselines are reported in both Tracks A and B
    base = df[df.track == "baseline"]
    df = pd.concat([df[df.track != "baseline"], base.assign(track="A", budget_independent=True), base.assign(track="B", budget_independent=True)], ignore_index=True)
    df["budget_independent"] = df["budget_independent"].eq(True)
    return df.sort_values(["track", "participation", "known_only", "method", "score_mode", "seed"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- verification
def verify(exp: Path, df: pd.DataFrame, out: Path):
    checks = {}
    # 1. independent recomputation of every reported metric from predictions.csv
    rows = []
    for rd in df.drop_duplicates("run_dir").run_dir:
        d = PROJECT / rd; pred = pd.read_csv(d / "predictions.csv"); m = json.loads((d / "metrics.json").read_text())
        open_set = not m.get("known_only", False) and pred["is_unknown"].any()
        known = m.get("known_classes") or json.loads((Path(m["rescored_from"]) / "bundle.json").read_text())["known_classes"]
        for k, v in recompute(pred, known).items():
            if k not in m:
                continue
            if k.startswith("unknown") and not open_set:
                v = None
            ref = m[k]; ok = (v is None and ref is None) or (v is not None and ref is not None and abs(v - ref) <= 1e-9)
            rows.append(dict(run=rd, metric=k, reported=ref, recomputed=v, agree=ok))
    rc = pd.DataFrame(rows); rc.to_csv(out / "independent_metric_recomputation.csv", index=False)
    checks["independent_recomputation"] = dict(values=len(rc), agree=int(rc.agree.sum()), runs=int(rc.run.nunique()), all_agree=bool(rc.agree.all()))
    # 2. protocol checks of every run
    pc = {}
    for rd in df.drop_duplicates("checkpoint_dir").checkpoint_dir:
        f = PROJECT / rd / "protocol_checks.json"
        if f.exists():
            c = json.loads(f.read_text()); pc[rd] = all(v is not False for k, v in c.items() if isinstance(v, bool))
    checks["protocol_checks_all_pass"] = dict(runs=len(pc), failing=[k for k, v in pc.items() if not v])
    # 3. identical client assignment across methods and tracks for each seed (open-set and known-only separately)
    bad = []
    for ko in (False, True):
        for s in SEEDS:
            hs = {sha(exp / t / f"{m}{'__known_only' if ko else ''}__seed{s}" / "client_assignment.csv")
                  for t in ("track_A", "track_B") for m in (FED if not ko else ["fed_full", "fed_sample_count", "fed_fedavg"]) + ["central_mlp_matched", "local_only_mlp"]}
            if len(hs) != 1:
                bad.append((s, ko))
    checks["client_assignment_identical_across_methods_and_tracks"] = dict(ok=not bad, mismatches=bad)
    # 4. checkpoint reuse: an independently trained softmax-mode run equals the prototype checkpoint + rescoring
    ver = {}
    for t in ("track_A", "track_B"):
        a, b, r = exp / t / "fed_full__seed42", exp / t / "VERIFY_fed_full_softmax_trained__seed42", exp / t / "fed_full__seed42__softmax_rescored"
        za, zb = np.load(a / "model.npz"), np.load(b / "model.npz")
        n = json.loads((a / "bundle.json").read_text())["n_param_arrays"]
        same_params = all(np.array_equal(za[f"arr_{i}"], zb[f"arr_{i}"]) for i in range(n))
        pa, pb = pd.read_csv(r / "predictions.csv"), pd.read_csv(b / "predictions.csv")
        same_pred = all(np.array_equal(pa[c].to_numpy(), pb[c].to_numpy()) for c in ["score", "threshold", "rejected", "predicted_known"])
        ma, mb = json.loads((r / "metrics.json").read_text()), json.loads((b / "metrics.json").read_text())
        same_m = all(abs(ma[k] - mb[k]) < 1e-12 for k in ENDPOINTS if isinstance(mb.get(k), float))
        ver[t] = dict(identical_parameters=same_params, identical_softmax_predictions=same_pred, identical_metrics=same_m)
    checks["checkpoint_reuse_verified"] = ver
    # 5. historical equivalence: Track A vs development_results_v3/weighting_balanced_sampling (seeds 42-51)
    hist = PROJECT / "historical_results/development_results_v3/weighting_balanced_sampling"; he = []
    for s in SEEDS:
        for hm, nm in (("full", "fed_full"), ("no-consistency", "fed_no_consistency"), ("sample-count", "fed_sample_count")):
            h = hist / f"seed_{s}_{hm}"
            if not (h / "model.npz").exists():
                he.append(dict(seed=s, method=nm, available=False)); continue
            zh, zn = np.load(h / "model.npz"), np.load(exp / "track_A" / f"{nm}__seed{s}" / "model.npz")
            keys = [k for k in zh.files if k in zn.files]
            mh, mn = json.loads((h / "metrics.json").read_text()), json.loads((exp / "track_A" / f"{nm}__seed{s}" / "metrics.json").read_text())
            common = [k for k in mh if isinstance(mh[k], (int, float)) and not isinstance(mh[k], bool) and isinstance(mn.get(k), (int, float))]
            he.append(dict(seed=s, method=nm, available=True, arrays_compared=len(keys), arrays_bit_identical=all(np.array_equal(zh[k], zn[k]) for k in keys),
                           metrics_compared=len(common), max_abs_metric_diff=max(abs(mh[k] - mn[k]) for k in common) if common else None))
    he = pd.DataFrame(he); he.to_csv(out / "historical_equivalence_10seed.csv", index=False)
    checks["historical_equivalence_track_A"] = dict(runs=int(he.available.sum()), all_arrays_bit_identical=bool(he.loc[he.available, "arrays_bit_identical"].all()),
                                                    max_abs_metric_diff=float(he.max_abs_metric_diff.max()))
    # 6. Track C at 100% participation equals Track B (same seeds, same schedule = all clients)
    tc = []
    for s in PLAN["tracks"]["C_partial_participation"]["seeds"]:
        for m in PLAN["tracks"]["C_partial_participation"]["methods"]:
            za, zb = np.load(exp / "track_C/p100" / f"{m}__seed{s}" / "model.npz"), np.load(exp / "track_B" / f"{m}__seed{s}" / "model.npz")
            tc.append(all(np.array_equal(za[f"arr_{i}"], zb[f"arr_{i}"]) for i in range(4)))
    checks["track_C_p100_equals_track_B"] = all(tc)
    (out / "VERIFICATION.json").write_text(json.dumps(checks, indent=2, default=str))
    return checks


# ----------------------------------------------------------------------------------------------- statistics
def summary(df):
    rows = []
    keys = ["track", "participation", "known_only", "method", "score_mode", "budget_independent"]
    for k, g in df.groupby(keys, dropna=False):
        for e in ENDPOINTS + ["runtime_seconds"]:
            v = pd.to_numeric(g[e], errors="coerce").dropna().to_numpy()
            if not len(v):
                continue
            n = len(v); m = v.mean(); sd = v.std(ddof=1) if n > 1 else np.nan
            h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append(dict(zip(keys, k), endpoint=e, n_seeds=n, mean=m, sd=sd, ci95_low=m - h, ci95_high=m + h, min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


def signflip_p(d):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if np.allclose(d, 0):
        return 1.0
    signs = np.array(list(itertools.product([1, -1], repeat=n)))
    return float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj


def pick(df, track, method, score, known_only=False, part=1.0):
    g = df[(df.track == track) & (df.method == method) & (df.known_only == known_only) & (df.participation == part)]
    if score is not None:
        g = g[g.score_mode == score]
    return g.set_index("seed")


def contrasts():
    """(family, track, participation, known_only, a, a_score, b, b_score, b_track, endpoints, score_setting)"""
    out = []
    eps_open = [PRIMARY] + CLOSED + POST + UNK
    for t in ("A", "B"):
        for ss in ("prototype", "softmax"):
            for b in FED[1:]:
                out.append(("F1_weighting", t, 1.0, False, "fed_full", ss, b, ss, t, eps_open, ss))
            for b, bs in (("central_mlp_matched", ss), ("local_only_mlp", "softmax"), ("historical_central_mlp_64_32", "softmax"), ("hgb", "softmax")):
                out.append(("F2_references", t, 1.0, False, "fed_full", ss, b, bs, t, eps_open, ss))
        for m in ("fed_full", "fed_sample_count", "central_mlp_matched"):
            out.append(("F3_scoring", t, 1.0, False, m, "prototype", m, "softmax", t, POST + UNK, "prototype-vs-softmax"))
        for b in ("fed_sample_count", "fed_fedavg", "central_mlp_matched"):
            out.append(("F5_known_only", t, 1.0, True, "fed_full", "none (known-only)", b, "none (known-only)", t, [PRIMARY] + CLOSED, "known-only"))
    for m in ("fed_full", "fed_sample_count"):
        out.append(("F4_budget_B_minus_A", "B", 1.0, False, m, "prototype", m, "prototype", "A", eps_open, "prototype"))
    for part in PLAN["tracks"]["C_partial_participation"]["participation"]:
        for b in ("fed_sample_count", "fed_fedavg"):
            out.append((f"C_participation_{int(part * 100)}", "C", part, False, "fed_full", "prototype", b, "prototype", "C", eps_open, "prototype"))
    return out


def paired(df):
    comp, per_seed = [], []
    for fam, t, part, ko, a, asc, b, bsc, bt, eps, setting in contrasts():
        A = pick(df, t, a, asc, ko, part); B = pick(df, bt, b, bsc, ko, part)
        seeds = sorted(set(A.index) & set(B.index))
        for e in eps:
            x = pd.to_numeric(A.loc[seeds, e], errors="coerce"); y = pd.to_numeric(B.loc[seeds, e], errors="coerce")
            ok = x.notna() & y.notna(); d = (x - y)[ok].to_numpy(); n = len(d)
            if n < 2:
                continue
            for s, v in zip(np.array(seeds)[ok.to_numpy()], d):
                per_seed.append(dict(family=fam, track=t, participation=part, comparison=(f"{a}[{asc}]@{t} - {b}[{bsc}]@{bt}" if t != bt else f"{a}[{asc}] - {b}[{bsc}]"), endpoint=e, seed=s, a=x[s], b=y[s], difference=v))
            m, sd = d.mean(), d.std(ddof=1); h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
            tp = stats.ttest_1samp(d, 0).pvalue if sd > 0 else (1.0 if m == 0 else 0.0)
            try:
                wp = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                wp = np.nan
            comp.append(dict(family=fam, track=t, participation=part, known_only=ko, score_setting=setting, comparison=(f"{a}[{asc}]@{t} - {b}[{bsc}]@{bt}" if t != bt else f"{a}[{asc}] - {b}[{bsc}]"),
                             method_a=a, score_a=asc, method_b=b, score_b=bsc, track_b=bt, endpoint=e, n_pairs=n,
                             mean_a=float(x[ok].mean()), mean_b=float(y[ok].mean()), mean_difference=m, sd_difference=sd,
                             ci95_low=m - h, ci95_high=m + h, cohens_dz=(m / sd if sd > 0 else np.nan),
                             n_a_better=int((d > 0).sum()), n_b_better=int((d < 0).sum()), n_ties=int((d == 0).sum()),
                             p_paired_t=float(tp), p_signflip_exact=signflip_p(d), p_wilcoxon=float(wp),
                             primary=(fam == "F1_weighting" and b == "fed_sample_count" and e == PRIMARY and setting == "prototype" and t == "A")))
    comp = pd.DataFrame(comp)
    comp["holm_family_key"] = comp[["family", "track", "participation", "score_setting", "endpoint"]].astype(str).agg("|".join, axis=1)
    comp["p_signflip_holm"] = comp.groupby("holm_family_key")["p_signflip_exact"].transform(lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
    comp["holm_family_size"] = comp.groupby("holm_family_key")["p_signflip_exact"].transform("size")
    comp["significant_holm_0.05"] = comp["p_signflip_holm"] < .05
    return comp, pd.DataFrame(per_seed)


# ----------------------------------------------------------------------------------------------- per-round diagnostics
def per_round(exp, out):
    wd, rd, cv, md = [], [], [], []
    for t, part, sub in [("A", 1.0, "track_A"), ("B", 1.0, "track_B")] + [("C", p, f"track_C/p{int(p * 100):03d}") for p in PLAN["tracks"]["C_partial_participation"]["participation"]]:
        meths = FED + ["central_mlp_matched", "local_only_mlp"] if t != "C" else PLAN["tracks"]["C_partial_participation"]["methods"]
        seeds = SEEDS if t != "C" else PLAN["tracks"]["C_partial_participation"]["seeds"]
        for s in seeds:
            ref = np.load(exp / sub / f"fed_sample_count__seed{s}" / "round_checkpoints.npz")
            ref_pred = pd.read_csv(exp / sub / f"fed_sample_count__seed{s}" / "predictions.csv")
            for m in meths:
                d = exp / sub / f"{m}__seed{s}"; tag = dict(track=t, participation=part, method=m, seed=s)
                cv.append(pd.read_csv(d / "convergence.csv").assign(**tag))
                if (d / "weight_diagnostics.csv").stat().st_size > 5 and m.startswith("fed"):
                    wd.append(pd.read_csv(d / "weight_diagnostics.csv").assign(**tag))
                    rd.append(pd.read_csv(d / "round_weight_diagnostics.csv").assign(**tag))
                if m in ("fed_sample_count", "local_only_mlp"):
                    continue
                z = np.load(d / "round_checkpoints.npz"); pr = pd.read_csv(d / "predictions.csv")
                for r in range(PLAN["common_config"]["rounds"]):
                    pa = np.concatenate([z[f"round{r}_arr_{i}"].ravel() for i in range(4)]); pb = np.concatenate([ref[f"round{r}_arr_{i}"].ravel() for i in range(4)])
                    md.append(dict(**tag, round=r, versus="fed_sample_count", param_rel_diff=float(np.linalg.norm(pa - pb) / np.linalg.norm(pb)),
                                   val_prediction_agreement=float((z["round_val_pred"][r] == ref["round_val_pred"][r]).mean())))
                md[-1].update(final_eval_prediction_agreement=float((pr.predicted_known.to_numpy() == ref_pred.predicted_known.to_numpy()).mean()),
                              final_eval_rejection_agreement=float((pr.rejected.to_numpy() == ref_pred.rejected.to_numpy()).mean()))
    W = pd.concat(wd, ignore_index=True); R = pd.concat(rd, ignore_index=True); C = pd.concat(cv, ignore_index=True); M = pd.DataFrame(md)
    W["weight_minus_sample_count"] = W["weight_applied"] - W["weight_if_sample-count"]
    W.to_csv(out / "per_round_client_diagnostics.csv", index=False); R.to_csv(out / "per_round_aggregate_diagnostics.csv", index=False)
    C.to_csv(out / "per_round_convergence.csv", index=False); M.to_csv(out / "per_round_model_differences.csv", index=False)
    return W, R, C, M


def participation_table(exp, out):
    rows = []
    for p in PLAN["tracks"]["C_partial_participation"]["participation"]:
        for s in PLAN["tracks"]["C_partial_participation"]["seeds"]:
            sch = json.loads((exp / f"track_C/schedules/p{int(p * 100):03d}_seed{s}.json").read_text())["schedule"]
            for m in PLAN["tracks"]["C_partial_participation"]["methods"]:
                d = exp / f"track_C/p{int(p * 100):03d}/{m}__seed{s}"
                r = pd.read_csv(d / "rounds.csv"); c = pd.read_csv(d / "communication.csv"); rr = json.loads((d / "run_record.json").read_text())
                actual = [sorted(r[(r["round"] == t) & r.arrived].client.tolist()) for t in range(len(sch))]
                cov = r[r.arrived].groupby("client").size().reindex(range(4), fill_value=0)
                rows.append(dict(participation=p, seed=s, method=m, schedule_matches_actual=actual == sch,
                                 mean_actual_participation=float(np.mean([len(a) for a in actual]) / 4),
                                 client_rounds_participated=";".join(map(str, cov.tolist())), clients_never_selected=int((cov == 0).sum()),
                                 min_client_rounds=int(cov.min()), runtime_seconds=rr.get("runtime_seconds"),
                                 upload_received_bytes=int(c.upload_received_bytes.sum()), download_model_bytes=int(c.download_model_bytes.sum()),
                                 broadcast_bytes=int(c.post_round_broadcast_bytes.sum()),
                                 prototype_bytes=int(c.prototype_stat_upload_bytes.sum() + c.prototype_broadcast_bytes.sum()),
                                 total_bytes=int(c[["upload_received_bytes", "download_model_bytes", "post_round_broadcast_bytes", "prototype_stat_upload_bytes", "prototype_broadcast_bytes"]].sum().sum())))
    t = pd.DataFrame(rows); t.to_csv(out / "track_C_participation_record.csv", index=False); return t


# ----------------------------------------------------------------------------------------------- figures
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MCOL = {"fed_full": COL[0], "fed_sample_count": COL[1], "fed_fedavg": COL[2], "central_mlp_matched": COL[3], "local_only_mlp": COL[4],
        "fed_no_quality": COL[5], "fed_no_consistency": COL[6], "fed_no_shift": COL[7]}
INK, INK2 = "#1f1f1f", "#6b6b6b"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="y", color="#ececec", lw=.6); ax.set_axisbelow(True)


def figures(df, comp, W, R, C, M, pt, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    fd = out / "figures"; fd.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK, "text.color": INK})
    # 1 convergence
    sel = ["fed_full", "fed_sample_count", "fed_fedavg", "central_mlp_matched", "local_only_mlp"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for j, t in enumerate(("A", "B")):
        for i, (col, lab) in enumerate((("val_loss", "Validation cross-entropy"), ("val_macro_f1", "Validation macro-F1"))):
            ax = axs[i, j]; style(ax)
            for m in sel:
                g = C[(C.track == t) & (C.method == m)].groupby("round")[col]; mu, sd = g.mean(), g.std()
                ax.plot(mu.index + 1, mu, color=MCOL[m], lw=2, label=m); ax.fill_between(mu.index + 1, mu - sd, mu + sd, color=MCOL[m], alpha=.12, lw=0)
            ax.set_ylabel(lab); ax.set_title(f"Track {t} ({'8x15' if t == 'A' else '8x60'}), mean ± SD over 10 seeds")
    axs[1, 0].set_xlabel("Communication round"); axs[1, 1].set_xlabel("Communication round")
    axs[0, 0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(fd / "fig01_convergence.png", dpi=160); plt.close(fig)
    # 2 performance: primary endpoint per method, per-seed points + mean and 95% CI
    for e, fn in ((PRIMARY, "fig02_primary_endpoint_by_method.png"), ("unknown_auroc", "fig03_unknown_auroc_by_method.png"), ("open_set_macro_f1", "fig04_open_set_macro_f1_by_method.png")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True)
        for ax, t in zip(axs, ("A", "B")):
            style(ax); ax.grid(axis="x", color="#ececec", lw=.6); ax.grid(axis="y", visible=False)
            g = df[(df.track == t) & ~df.known_only & df[e].notna()]
            g = g[~((g.score_mode == "softmax") & (e == PRIMARY) & g.method.isin(FED + ["central_mlp_matched"]))]
            labels = sorted({(m, s) for m, s in zip(g.method, g.score_mode)}, key=lambda x: (x[0] not in FED, x))
            for i, (m, s) in enumerate(labels):
                v = g[(g.method == m) & (g.score_mode == s)][e].to_numpy(float); mu = v.mean(); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                ax.scatter(v, np.full(len(v), i) + np.linspace(-.15, .15, len(v)), s=10, color="#9c9c9c", zorder=2)
                ax.errorbar(mu, i, xerr=h, fmt="o", color=COL[0], ms=6, capsize=3, lw=1.5, zorder=3)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels([m if e == PRIMARY else f"{m} [{s}]" for m, s in labels], fontsize=7.5)
            ax.set_title(f"Track {t}: {e}\n(grey = seeds, blue = mean ± 95% CI)"); ax.set_xlabel(e)
        fig.tight_layout(); fig.savefig(fd / fn, dpi=160); plt.close(fig)
    # 5 forest plot of paired differences (primary endpoint)
    c = comp[(comp.endpoint == PRIMARY) & comp.family.isin(["F1_weighting", "F2_references"]) & (comp.score_setting == "prototype")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, t in zip(axs, ("A", "B")):
        g = c[c.track == t].reset_index(drop=True); style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#ececec", lw=.6)
        ax.axvline(0, color=INK2, lw=1)
        ax.errorbar(g.mean_difference, range(len(g)), xerr=[g.mean_difference - g.ci95_low, g.ci95_high - g.mean_difference], fmt="o", color=COL[0], capsize=3)
        ax.set_yticks(range(len(g))); ax.set_yticklabels([f"{r.method_b}  (Holm p={r.p_signflip_holm:.3f})" for r in g.itertuples()], fontsize=7.5)
        ax.set_title(f"Track {t}: fed_full minus comparator, {PRIMARY}\npaired mean ± 95% CI, 10 seeds"); ax.set_xlabel("Paired difference")
    fig.tight_layout(); fig.savefig(fd / "fig05_paired_differences_primary.png", dpi=160); plt.close(fig)
    # 6 confusion matrices (summed over seeds, row-normalised)
    known = PLAN["data"]["known_classes"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    for i, t in enumerate(("A", "B")):
        for j, m in enumerate(("fed_full", "fed_sample_count")):
            tot = None
            for s in SEEDS:
                cm = pd.read_csv(PROJECT / df[(df.track == t) & (df.method == m) & (df.seed == s) & (df.score_mode == "prototype") & ~df.known_only].run_dir.iloc[0] / "confusion_matrix.csv", index_col=0)
                tot = cm if tot is None else tot + cm
            nm = tot.div(tot.sum(1), axis=0); ax = axs[i, j]
            ax.imshow(nm.to_numpy(float), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(nm.shape[1])); ax.set_xticklabels(nm.columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(nm.shape[0])); ax.set_yticklabels(nm.index, fontsize=7)
            for (a, b), v in np.ndenumerate(nm.to_numpy(float)):
                ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > .55 else INK)
            ax.set_title(f"Track {t}: {m} [prototype], 10 seeds pooled\nrows = true, columns = final prediction", fontsize=8.5)
    fig.tight_layout(); fig.savefig(fd / "fig06_confusion_matrices.png", dpi=160); plt.close(fig)
    # 7 ROC / PR (BruteForce development unknown vs known validation), pooled over seeds
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.5))
    combos = [("fed_full", "prototype"), ("fed_full", "softmax"), ("fed_sample_count", "prototype"), ("central_mlp_matched", "prototype"), ("hgb", "softmax")]
    for i, t in enumerate(("A", "B")):
        for k, (m, s) in enumerate(combos):
            fpr_g = np.linspace(0, 1, 201); tprs, precs = [], []; rec_g = np.linspace(0, 1, 201)
            for sd in SEEDS:
                p = pd.read_csv(PROJECT / df[(df.track == t) & (df.method == m) & (df.seed == sd) & (df.score_mode == s) & ~df.known_only].run_dir.iloc[0] / "predictions.csv")
                f, tp, _ = roc_curve(p.is_unknown, p.score); tprs.append(np.interp(fpr_g, f, tp))
                pr, rc, _ = precision_recall_curve(p.is_unknown, p.score); precs.append(np.interp(rec_g, rc[::-1], pr[::-1]))
            auc = df[(df.track == t) & (df.method == m) & (df.score_mode == s) & ~df.known_only].unknown_auroc.mean()
            ap_ = df[(df.track == t) & (df.method == m) & (df.score_mode == s) & ~df.known_only].unknown_auprc.mean()
            ls = "--" if m == "fed_sample_count" else "-"
            axs[i, 0].plot(fpr_g, np.mean(tprs, 0), color=COL[k], lw=2, ls=ls, label=f"{m} [{s}] AUROC {auc:.3f}")
            axs[i, 1].plot(rec_g, np.mean(precs, 0), color=COL[k], lw=2, ls=ls, label=f"{m} [{s}] AP {ap_:.3f}")
        prev = df[(df.track == t) & ~df.known_only].unknown_prevalence.dropna().iloc[0]
        axs[i, 0].plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--"); axs[i, 1].axhline(prev, color="#bdbdbd", lw=1, ls="--")
        for ax, (xl, yl) in zip(axs[i], (("False-positive rate (known rejected)", "True-positive rate (BruteForce)"), ("Recall (BruteForce)", "Precision"))):
            style(ax); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(frameon=False, fontsize=7); ax.set_title(f"Track {t}: mean curve over 10 seeds (development)")
    fig.tight_layout(); fig.savefig(fd / "fig07_roc_pr.png", dpi=160); plt.close(fig)
    # 8 client weighting: applied - sample-count weight per client and round (fed_full)
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    for i, t in enumerate(("A", "B")):
        g = W[(W.track == t) & (W.method == "fed_full")]
        for j, (col, lab) in enumerate((("weight_minus_sample_count", "Applied weight − sample-count weight"), ("quality_ema", "Quality EMA r"), ("consistency", "Consistency q"))):
            ax = axs[i, j]; style(ax)
            for k in range(4):
                h = g[g.client == k].groupby("round")[col]; mu, sd = h.mean(), h.std()
                ax.plot(mu.index + 1, mu, color=COL[k], lw=2, label=f"client {k}"); ax.fill_between(mu.index + 1, mu - sd, mu + sd, color=COL[k], alpha=.12, lw=0)
            ax.set_title(f"Track {t}: {lab}", fontsize=9); ax.set_xlabel("Round")
        axs[i, 0].axhline(0, color=INK2, lw=1)
    axs[0, 0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(fd / "fig08_client_weighting.png", dpi=160); plt.close(fig)
    # 9 TV distance & aggregate difference vs sample-count per round, and model divergence
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, t in enumerate(("A", "B")):
        g = R[(R.track == t) & (R.method == "fed_full")].groupby("round")
        axs[0].plot(g["tv_applied_vs_sample-count"].mean().index + 1, g["tv_applied_vs_sample-count"].mean(), color=COL[k], lw=2, label=f"Track {t}")
        axs[1].plot(g["rel_aggregate_diff_vs_sample-count"].mean().index + 1, g["rel_aggregate_diff_vs_sample-count"].mean(), color=COL[k], lw=2, label=f"Track {t}")
        h = M[(M.track == t) & (M.method == "fed_full")].groupby("round")["param_rel_diff"].mean()
        axs[2].plot(h.index + 1, h, color=COL[k], lw=2, label=f"Track {t}")
    for ax, ttl in zip(axs, ("TV(applied, sample-count) weights", "Relative aggregate difference vs sample-count", "Relative parameter difference, fed_full vs fed_sample_count")):
        style(ax); ax.set_title(ttl, fontsize=9); ax.set_xlabel("Round"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "fig09_weight_divergence.png", dpi=160); plt.close(fig)
    # 10 clipping and norms
    fig, ax = plt.subplots(figsize=(6, 3.8)); style(ax)
    for k, t in enumerate(("A", "B")):
        g = W[(W.track == t) & (W.method == "fed_full")].groupby("round")["update_norm_before_clip"]
        ax.plot(g.mean().index + 1, g.mean(), color=COL[k], lw=2, label=f"Track {t} mean update norm"); ax.fill_between(g.mean().index + 1, g.min(), g.max(), color=COL[k], alpha=.12, lw=0)
    ax.axhline(PLAN["common_config"]["clip_radius"], color=COL[7], lw=1.2, ls="--", label="clip radius R = 1")
    ax.set_xlabel("Round"); ax.set_ylabel("‖Δ‖ before clipping (band = min–max)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "fig10_update_norms_clipping.png", dpi=160); plt.close(fig)
    # 11 Track C
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, e in zip(axs, (PRIMARY, "unknown_auroc")):
        style(ax)
        for k, m in enumerate(PLAN["tracks"]["C_partial_participation"]["methods"]):
            g = df[(df.track == "C") & (df.method == m) & (df.score_mode == "prototype")].groupby("participation")[e]
            ax.errorbar(g.mean().index + (k - 1) * .01, g.mean(), yerr=g.std(), color=MCOL[m], marker="o", capsize=3, lw=2, label=m)
        ax.set_xlabel("Participation fraction (3 seeds, mean ± SD)"); ax.set_title(f"Track C (8x60): {e}", fontsize=9); ax.set_xticks([.5, .75, 1])
    axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(fd / "fig11_track_C_participation.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); exp = PROJECT / a.exp; out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    df = collect(exp); df.to_csv(out / "all_results_long.csv", index=False)
    for t in ("A", "B", "C"):
        df[df.track == t].to_csv(PROJECT / f"RESULTS_TRACK_{t}.csv", index=False)
    checks = verify(exp, df, out)
    summary(df).to_csv(PROJECT / "SUMMARY_STATISTICS.csv", index=False)
    comp, per_seed = paired(df)
    per_seed.to_csv(out / "paired_differences_per_seed.csv", index=False)
    comp.drop(columns=["p_paired_t", "p_signflip_exact", "p_wilcoxon", "p_signflip_holm", "significant_holm_0.05", "holm_family_key", "holm_family_size"]).to_csv(PROJECT / "PAIRED_COMPARISONS.csv", index=False)
    comp[["family", "track", "participation", "score_setting", "comparison", "endpoint", "n_pairs", "mean_difference", "cohens_dz", "p_paired_t", "p_signflip_exact",
          "p_wilcoxon", "holm_family_key", "holm_family_size", "p_signflip_holm", "significant_holm_0.05", "primary"]].to_csv(PROJECT / "STATISTICAL_TESTS.csv", index=False)
    W, R, C, M = per_round(exp, out); pt = participation_table(exp, out)
    figures(df, comp, W, R, C, M, pt, out)
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
