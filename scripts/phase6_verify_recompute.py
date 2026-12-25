"""Phase VI independent verification and recomputation (does not import the runner's scoring code or sklearn).
Per run (2,240): directory, command = plan command, seed, schema, CICIoT2023-only training cache hashes, engine protocol checks, model input
features = mode schema, saved external arrays present. Recomputes closed-set and novelty endpoints from external_<mode>_rows.npz and the
CICIoMT2024 labels, compares with endpoints_per_run.csv, recomputes X1-X5 (primary: Holm; sensitivity: descriptive).
Writes EXTERNAL_RESULTS_PER_SEED.csv, EXTERNAL_HYPOTHESIS_RESULTS.csv, SENSITIVITY_ANALYSIS.csv, runs/external*/run_integrity.csv, sha sums."""
import hashlib, itertools, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT / "scripts")); sys.argv = sys.argv[:1]
import phase4_confirmation as pc  # noqa: E402  (job enumeration only)
P = json.loads((PROJECT / "EXTERNAL_EVALUATION_PLAN.json").read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(PROJECT / "EXTERNAL_EVALUATION_PLAN.json") == (PROJECT / "configs/EXTERNAL_EVALUATION_PLAN.sha256").read_text().split()[0]
for f, h in {**P["freeze"]["code_sha256"], **P["freeze"]["data_sha256"]}.items():
    assert sha(PROJECT / f) == h, f
cache_files = json.loads((PROJECT / "data_manifests/exec_cache_dev_seen/cache_metadata.json").read_text())["files"]
ext = pd.read_pickle(PROJECT / P["modes"]["external"]["ext_cache"]).sort_values("_order").reset_index(drop=True); FAM = ext._family.to_numpy()


def jobs(mode):
    m = P["modes"][mode]
    for d, c in pc.jobs(P, mode):
        arm = d.name.rsplit("__seed", 1)[0]
        if (not m.get("scenarios_subset") or d.parent.name in m["scenarios_subset"]) and (not m.get("arms_subset") or arm in m["arms_subset"]):
            yield d, c, arm


def f1(y, p, c):
    tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c)); return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def recompute(d, mode, M):
    known = json.loads((d / "metrics.json").read_text())["known_classes"]; z = np.load(d / f"external_{mode}_rows.npz")
    pred = np.array(known)[z["closed_pred"].astype(int)]; A = M["known_attack_families"]; ka = np.isin(FAM, A); r = {}
    for c in A:
        r[f"f1_{c}"] = f1(FAM[ka], pred[ka], c)
    r["f1_known"] = float(np.mean([r[f"f1_{c}"] for c in A])); r["benign_misclassified_closed"] = float(np.mean(pred[FAM == "Benign"] != "Benign"))
    kn = np.isin(FAM, known)
    for k in ("F", "R"):
        if f"{k}_score_norm" in z:
            nov = z[f"{k}_score_norm"].astype(np.float64) > 1
            r[f"{k}_tpr_novel"] = float(nov[FAM == M["novel_family"]].mean()); r[f"{k}_tpr_secondary"] = float(nov[FAM == M["secondary_novel_family"]].mean())
            r[f"{k}_fpr_known_ext"] = float(nov[kn].mean()); r[f"{k}_fpr_known_ext_macro"] = float(np.mean([nov[FAM == f].mean() for f in sorted(set(FAM[kn]))]))
            for f in sorted(set(FAM[kn])):
                r[f"{k}_novel_rate_{f}"] = float(nov[FAM == f].mean())
    return r


def signflip(x, n_mc=200000):
    x = np.asarray(x, float); n = len(x)
    rng = np.random.Generator(np.random.PCG64(20261219)); null = ((rng.integers(0, 2, (n_mc, n)) * 2 - 1) * np.abs(x)).mean(1)
    return float((1 + np.sum(null >= x.mean() - 1e-15)) / (n_mc + 1))


def hyp(R, mode):
    seeds = P["modes"][mode]["seeds"]; out = []
    get = lambda sc, arm, col: R[(R.scenario == sc) & (R.arm == arm)].set_index("seed")[col].reindex(seeds)
    for hid, h in P["statistical_analysis_plan"]["primary_hypotheses"].items():
        if h["type"] == "paired_difference":
            diffs, miss = [], 0
            for sc in h["scenarios"]:
                a, b = get(sc, h["arm"], h["metric"]), get(sc, h["comparator"], h["metric"]); miss += int(a.isna().sum() + b.isna().sum())
                diffs.append((a.fillna(0.0) - b.fillna(b.max())).to_numpy())
            est = np.mean(diffs, 0); x = est - h["null_value"]
        else:
            v = get(h["scenarios"][0], h["arm"], h["metric"]); miss = int(v.isna().sum()); est = v.fillna(h["worst_case_if_missing"]).to_numpy()
            x = (est - h["null_value"]) * (1 if h["alternative"] == "greater" else -1)
        sd = est.std(ddof=1); t = stats.ttest_1samp(x, 0.0, alternative="greater") if x.std() > 0 else None
        ci = stats.t.interval(0.95, len(est) - 1, loc=est.mean(), scale=stats.sem(est)) if sd > 0 else (est.mean(), est.mean())
        out.append(dict(analysis=mode, hypothesis=hid, statement=h["statement"], metric=h["metric"], null_value=h["null_value"], alternative=h["alternative"],
                        n_seeds=len(est), missing_imputed_worst_case=miss, estimate=est.mean(), sd_over_seeds=sd, ci95_low=ci[0], ci95_high=ci[1],
                        t_stat=t.statistic if t else np.nan, p_t_one_sided=t.pvalue if t else (0.0 if x.mean() > 0 else 1.0), p_signflip_one_sided=signflip(x),
                        seeds_favouring_alternative=int((x > 0).sum())))
    H = pd.DataFrame(out); p = H.p_t_one_sided.to_numpy(); o = np.argsort(p); adj = np.empty(len(p)); adj[o] = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o]))
    H["p_holm"] = adj; H["reject_H0_holm_0.05"] = (H.p_holm < 0.05) if mode == "external" else np.nan
    if mode != "external":
        H["note"] = "descriptive sensitivity analysis: no Holm family, no claims"
    return H


def flat_ok(f):
    return all(v for v in json.loads(f.read_text()).values() if isinstance(v, bool))


per_seed, integ, sums, H_all, cmp = [], [], [], [], {}
for mode in ("external", "external_sens"):
    M = P["modes"][mode]; O = PROJECT / M["output_dir"]; ep = pd.read_csv(O / "endpoints_per_run.csv").set_index("run"); rows = []
    for d, cmd, arm in jobs(mode):
        rel = str(d.relative_to(PROJECT)); r = dict(analysis=mode, run=rel, exists=d.exists())
        if d.exists():
            log = (d / "execution.log").read_text(encoding="utf8"); rr = json.loads((d / "run_record.json").read_text()); pv = rr.get("data_provenance", {})
            r.update(command_matches_plan=log.splitlines()[0] == subprocess.list2cmdline(cmd), seed_ok=rr.get("seed") == int(d.name.rsplit("__seed", 1)[1]),
                     ciciot2023_only_cache_ok=pv.get("cache_files_sha256") == cache_files and str(pv.get("cache", "")).endswith("exec_cache_dev_seen") and rr["config"].get("development") is True,
                     schema_ok=json.loads((d / "bundle.json").read_text())["features"] == M["schema_features"] and rr["config"].get("schema") == M["data_args"][-1],
                     protocol_checks_ok=flat_ok(d / "protocol_checks.json"), external_rows_saved=(d / f"external_{mode}_rows.npz").exists(), scored=rel in ep.index,
                     train_wall_s=float(log.split("wall ")[1].split("s")[0]))
            if r["scored"] and r["external_rows_saved"]:
                rc = recompute(d, mode, M); rows.append(dict(analysis=mode, scenario=d.parent.name, arm=arm, seed=int(d.name.rsplit("__seed", 1)[1]), run=rel, **rc))
                for k, v in rc.items():
                    if k in ep.columns and pd.notna(ep.loc[rel, k]):
                        cmp[(mode, k)] = max(cmp.get((mode, k), 0.0), abs(float(ep.loc[rel, k]) - v))
            sums += [f"{sha(d / a)}  {(d / a).relative_to(PROJECT).as_posix()}" for a in ("model.npz", "round_checkpoints.npz", "metrics.json", "execution.log", f"external_{mode}_rows.npz") if (d / a).exists()]
        integ.append(r)
    R = pd.DataFrame(rows); H_all.append(hyp(R, mode))
    full = R.merge(ep.reset_index().add_prefix("runner_").rename(columns={"runner_run": "run"}), on="run", how="left"); per_seed.append(full)
I = pd.DataFrame(integ); chk = [c for c in I.columns if c not in ("analysis", "run", "train_wall_s")]; I["all_ok"] = I[chk].fillna(False).astype(bool).all(axis=1)
for mode in ("external", "external_sens"):
    O = PROJECT / P["modes"][mode]["output_dir"]; I[I.analysis == mode].to_csv(O / "run_integrity.csv", index=False)
(PROJECT / "runs/external/EXTERNAL_RUN_SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
pd.concat(per_seed).to_csv(PROJECT / "EXTERNAL_RESULTS_PER_SEED.csv", index=False)
H = pd.concat(H_all); H.to_csv(PROJECT / "EXTERNAL_HYPOTHESIS_RESULTS.csv", index=False)
# runner agreement for the primary family
pr = pd.read_csv(PROJECT / "runs/external/primary_hypotheses.csv").set_index("hypothesis"); hp = H[H.analysis == "external"].set_index("hypothesis")
agree = bool(((hp.estimate - pr.estimate).abs() < 1e-9).all() and ((hp.p_holm - pr.p_holm).abs() < 1e-9).all() and (hp["reject_H0_holm_0.05"] == pr["reject_H0_at_0.05"].astype(bool)).all())
# sensitivity table: primary vs 34-feature estimates, plus matched arm/scenario/seed endpoint differences
s = H[H.analysis == "external_sens"].set_index("hypothesis")
S = pd.DataFrame(dict(primary_estimate=hp.estimate, primary_ci_low=hp.ci95_low, primary_ci_high=hp.ci95_high, primary_reject=hp["reject_H0_holm_0.05"],
                      sens34_estimate=s.estimate, sens34_ci_low=s.ci95_low, sens34_ci_high=s.ci95_high, difference_sens_minus_primary=s.estimate - hp.estimate)).reset_index()
S["sens34_same_side_of_null"] = [(np.sign(a - n) == np.sign(b - n)) for a, b, n in zip(S.primary_estimate, S.sens34_estimate, hp.null_value.to_numpy())]
S.to_csv(PROJECT / "SENSITIVITY_ANALYSIS.csv", index=False)
summary = dict(runs=len(I), all_ok=int(I.all_ok.sum()), failing={c: int((~I[c].fillna(False).astype(bool)).sum()) for c in chk},
               max_abs_endpoint_diff={f"{m}:{k}": v for (m, k), v in cmp.items()}, primary_hypotheses_agree_with_runner=agree,
               train_wall_s_mean=I.groupby("analysis").train_wall_s.mean().round(2).to_dict())
(PROJECT / "runs/external/independent_verification.json").write_text(json.dumps(summary, indent=1)); print(json.dumps(summary, indent=1))
print(H[["analysis", "hypothesis", "estimate", "ci95_low", "ci95_high", "p_t_one_sided", "p_holm", "reject_H0_holm_0.05"]].to_string())
