"""Phase IV confirmation runner (FINAL_CONFIRMATION_PLAN.json).

    --mode rehearsal : DEVELOPMENT ONLY. Evaluation groups are development val captures (DDoS: SlowLoris, ICMP_Fragmentation;
                       Recon: VulnerabilityScan; Benign: val segment). Validates code paths, endpoints, missing-metric
                       handling and statistics. Results are NOT evidence.
    --mode confirm   : LOCKED. Requires configs/CONFIRMATION_APPROVAL.json containing the plan sha256.
v1.2: evaluation rows are restricted to the mode's evaluation_role (rehearsal: val; confirm: test); isolation of evaluation rows from
fit/calibration/seen/bank rows is asserted per run; per-capture secondary endpoints and per-row pipeline outputs are written.
Steps: run (engine jobs) -> evaluate (per-run endpoints) -> analyse (hypotheses H1-H5, Holm, secondary).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
from fedopenid.scoring import calibrate_threshold  # noqa: E402

PLAN_F = PROJECT / "FINAL_CONFIRMATION_PLAN.json"
PY = sys.executable
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_plan(mode):
    plan = json.loads(PLAN_F.read_text())
    frozen = (PROJECT / "configs/FINAL_CONFIRMATION_PLAN.sha256").read_text().split()[0]
    if sha(PLAN_F) != frozen:
        raise SystemExit("plan hash mismatch")
    for f, h in plan["freeze"]["code_sha256"].items():
        if sha(PROJECT / f) != h:
            raise SystemExit(f"code hash mismatch: {f}")
    for f, h in plan["freeze"]["data_manifest_sha256"].items():
        if sha(PROJECT / f) != h:
            raise SystemExit(f"manifest hash mismatch: {f}")
    if mode == "confirm":
        appr = PROJECT / "configs/CONFIRMATION_APPROVAL.json"
        if not appr.exists() or json.loads(appr.read_text()).get("plan_sha256") != frozen:
            raise SystemExit("CONFIRMATION LOCKED: no approval file matching the frozen plan hash")
    return plan


def out_dir(plan, mode):
    return PROJECT / plan["modes"][mode]["output_dir"]


# ------------------------------------------------------------------ engine jobs
def jobs(plan, mode):
    m = plan["modes"][mode]; f = plan["fixed_config"]; out = []
    for sc, s in plan["scenarios"].items():
        for arm, flags in plan["arms"].items():
            if arm in plan["clean_only_arms"] and (s["attack"] or "--participation" in s["flags"]):  # central reference cannot attack or sub-sample
                continue
            for seed in m["seeds"]:
                d = out_dir(plan, mode) / "runs" / sc / f"{arm}__seed{seed}"
                cmd = [PY, "scripts/train_federated.py", *m["data_args"], "--seed", str(seed), "--clients", str(s["clients"]), "--rounds", str(s["rounds"]),
                       "--steps", str(s["steps"]), "--rho", str(f["rho"]), "--scenario", f["scenario"], "--class-balance", "--hidden", *map(str, f["hidden"]),
                       "--xi", str(f["xi"]), "--exponent", str(f["exponent"]), "--score-mode", f["score_mode"], "--out", str(d)]
                out.append((d, cmd + s["flags"] + flags))
    return out


def run_one(item):
    d, cmd = item
    if (d / "metrics.json").exists():
        return d, 0
    rc = 1
    for _ in range(2):  # one rerun on failure (plan: missing_and_failed_runs)
        d.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True); rc = r.returncode
        (d / "execution.log").write_text(subprocess.list2cmdline(cmd) + f"\n\nwall {time.perf_counter() - t0:.2f}s\n\n" + r.stdout + r.stderr, encoding="utf8")
        if rc == 0:
            break
    return d, rc


# ------------------------------------------------------------------ evaluation-feature cache (same code path in both modes)
def build_eval_cache(P, mode, O):
    """Features for every manifest row of the mode's roles, loaded from RAW CSVs by the engine's hash-verifying loader.
    rehearsal: development roles only, and checked against the verified development cache; confirm: includes reserved test rows."""
    f = O / "eval_cache.csv.gz"
    if f.exists():
        return f
    from fedopenid.data.ciciot2023 import DEV_ROLES, ROLES, load_manifest_rows
    from fedopenid.schema import FeatureSchema, LabelMapping
    roles = DEV_ROLES if mode == "rehearsal" else ROLES
    src = json.loads((PROJECT / P["freeze"]["source_sha256"]).read_text())
    d = load_manifest_rows(P["raw_root"], PROJECT / P["modes"][mode]["manifest"], FeatureSchema.load(None), LabelMapping.load(), roles=roles,
                           verify_hash=True, source_sha256=src, progress=lambda m: None)
    if mode == "rehearsal":
        assert not set(d._split) - set(DEV_ROLES)
        ref = pd.read_csv(PROJECT / P["modes"]["rehearsal"]["cache"], float_precision="round_trip").set_index(["_source", "_row"]).sort_index()
        dd = d.set_index(["_source", "_row"]).sort_index(); feats = [c for c in ref.columns if not c.startswith("_")]
        assert dd.index.equals(ref.index), "raw-loaded rows differ from the verified development cache"
        x, y = dd[feats].to_numpy(float), ref[feats].to_numpy(float)
        ok = (x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-12 * np.maximum(np.abs(y), 1e-300))
        assert ok.all(), "raw-loaded features differ from the verified development cache"
    d.to_csv(f, index=False)
    return f


# ------------------------------------------------------------------ endpoints
def tau_attribution(conf, correct, target):
    if len(conf) == 0:
        return np.inf
    o = np.argsort(-conf); c, ok = conf[o], correct[o]; acc = np.cumsum(ok) / np.arange(1, len(ok) + 1); feas = np.flatnonzero(acc >= target)
    return float(c[feas.max()]) if len(feas) else np.inf


def kth(bank, q, k):
    return NearestNeighbors(n_neighbors=k).fit(bank).kneighbors(q)[0][:, -1] if len(q) else np.array([])


def assign_seen(seen, ca, seed):
    """Seen rows are owned by clients in proportion to each client's share of the row's source capture (fixed seed)."""
    rng = np.random.default_rng(seed + 777); tr = ca[ca._split == "train"]; share = tr.groupby(["_source", "_client"]).size().unstack(fill_value=0)
    cl = np.empty(len(seen), int)
    for i, src in enumerate(seen._source.to_numpy()):
        p = share.loc[src].to_numpy(float); cl[i] = rng.choice(len(p), p=p / p.sum())
    return cl


def pipeline_endpoints(prefix, s_eval, pred_eval, conf_eval, y_eval, fam_eval, s_seen, pred_seen, y_seen, tau_ok_att, known, P):
    """Shared endpoint definitions for the federated hidden-embedding (F) and raw-feature (R) pipelines. Scores are already
    normalised by the owning client's tau_nov (novel <=> s > 1)."""
    e = {}; dr = np.isin(fam_eval, P["evaluation"]["dr_families"]); ben = fam_eval == "Benign"
    nov_e, nov_s = s_eval > 1, s_seen > 1
    e[f"{prefix}_tpr_dr"] = float(nov_e[dr].mean())
    for f in P["evaluation"]["dr_families"]:
        e[f"{prefix}_tpr_{f}"] = float(nov_e[fam_eval == f].mean())
    e[f"{prefix}_fpr_seen"] = float(nov_s.mean())
    e[f"{prefix}_auroc_dr_vs_seen"] = float(roc_auc_score(np.r_[np.ones(dr.sum()), np.zeros(len(s_seen))], np.r_[s_eval[dr], s_seen]))
    fam_ok = ~nov_s
    e[f"{prefix}_familiar_f1_seen"] = float(f1_score(y_seen[fam_ok], pred_seen[fam_ok], labels=list(range(len(known))), average="macro", zero_division=0)) if fam_ok.any() else None
    e[f"{prefix}_familiar_coverage_seen"] = float(fam_ok.mean())
    tau_att, _ = tau_ok_att
    n = nov_e & dr; att = n & (conf_eval >= tau_att)
    e[f"{prefix}_attr_coverage"] = float(att[n].mean()) if n.any() else None
    e[f"{prefix}_attr_selective_acc"] = float((pred_eval[att] == y_eval[att]).mean()) if att.any() else None
    e[f"{prefix}_attr_undefined"] = bool(not att.any()); e[f"{prefix}_tau_att_finite"] = bool(np.isfinite(tau_att))
    if ben.any():
        e[f"{prefix}_benign_novelty_fp"] = float(nov_e[ben].mean())
        e[f"{prefix}_benign_misclassified_familiar"] = float(((~nov_e) & (pred_eval != 0))[ben].mean())
    sb = y_seen == 0
    if sb.any():
        e[f"{prefix}_seen_benign_novelty_fp"] = float(nov_s[sb].mean())
    return e


def evaluate_run(args):
    d, sc, arm, seed, P, mode, full_pipeline = args
    from fedopenid.artifacts import Bundle
    from fedopenid.model import forward
    m = json.loads((d / "metrics.json").read_text()); known = m["known_classes"]; fidx = {f: i for i, f in enumerate(known)}
    M = P["modes"][mode]; pred = pd.read_csv(d / "predictions.csv")
    ev = pred[pred._fine.isin(M["evaluation_groups"]) & pred._split.eq(M["evaluation_role"])].reset_index(drop=True)
    assert len(ev) and set(ev._fine) == set(M["evaluation_groups"]), "evaluation groups missing"
    ca0 = pd.read_csv(d / "client_assignment.csv"); key = lambda fr: set(zip(fr._source, fr._row))
    fit = ca0[ca0._split.isin({"train", "val", "cal"} - {M["evaluation_role"]})]  # rehearsal evaluates val rows (development only)
    fitk = key(fit) | key(pd.read_csv(d / "preprocessing_initial_rows.csv"))
    assert not key(ev) & fitk and not set(ev._source) & set(fit._source), "evaluation rows overlap fit/calibration rows"
    fam = ev._family.to_numpy(); dr = np.isin(fam, P["evaluation"]["dr_families"])
    row = dict(scenario=sc, arm=arm, seed=seed, run=str(d.relative_to(PROJECT)))
    row["f1_dr"] = float(f1_score(fam[dr], ev.predicted_known[dr], labels=P["evaluation"]["dr_families"], average="macro", zero_division=0))
    for f in P["evaluation"]["dr_families"]:
        row[f"f1_{f}"] = float(f1_score(fam[dr], ev.predicted_known[dr], labels=[f], average="macro", zero_division=0))
    ben = fam == "Benign"
    row["benign_eval_misclassified_closed"] = float((ev.predicted_known[ben] != "Benign").mean()) if ben.any() else None
    wd = pd.read_csv(d / "weight_diagnostics.csv") if (d / "weight_diagnostics.csv").stat().st_size > 5 else pd.DataFrame()
    flags = pd.read_csv(PROJECT / M["row_flags"]).set_index(["_source", "_row"]).vector_in_dev_file if M.get("row_flags") else None
    ov = flags.reindex(list(zip(ev._source, ev._row))).fillna(False).to_numpy(bool) if flags is not None else np.zeros(len(ev), bool)
    for g in M["evaluation_groups"]:  # per-capture secondary endpoints (closed-set); _nooverlap excludes rows whose vector occurs in a dev file
        gm = (ev._fine == g).to_numpy(); f = fam[gm][0]
        for suf, keep in (("", np.ones(len(ev), bool)), ("_nooverlap", ~ov)):
            gk = gm & keep; row[f"cap__{g}__n{suf}"] = int(gk.sum())
            if f == "Benign":
                row[f"cap__{g}__misclassified{suf}"] = float((ev.predicted_known[gk] != "Benign").mean()) if gk.any() else None
            else:
                tp = (ev.predicted_known[gk] == f).sum(); fp = ((ev.predicted_known == f) & dr & (fam != f) & keep).sum()
                row[f"cap__{g}__recall{suf}"] = float(tp / gk.sum()) if gk.any() else None
                row[f"cap__{g}__f1{suf}"] = float(2 * tp / (2 * tp + fp + gk.sum() - tp)) if gk.any() else None
    nA = P["scenarios"][sc]["attackers"]
    if nA and len(wd) and "consistency" in wd:
        late = wd[wd["round"] >= 1]; g = late[late.client < nA].consistency.mean() - late[late.client >= nA].consistency.mean(); row["capture"] = bool(g > 0)
    if not full_pipeline:
        return row
    # ---------------- federated hidden-embedding pipeline (F) and raw-feature pipeline (R)
    b = Bundle(d); data = pd.read_csv(out_dir(P, mode) / "eval_cache.csv.gz", float_precision="round_trip").set_index(["_source", "_row"])
    seen = pd.read_csv(PROJECT / P["freeze"]["seen_holdout"], float_precision="round_trip")
    ca = pd.read_csv(d / "client_assignment.csv"); tr = ca[ca._split == "train"].reset_index(drop=True); cal = pd.read_csv(d / "calibration_scores.csv")
    seen["_client"] = assign_seen(seen, ca, seed); K = int(tr._client.max()) + 1
    assert not key(ev) & (key(tr) | key(cal) | key(seen)) and not set(ev._source) & (set(tr._source) | set(cal._source) | set(seen._source)), "evaluation rows overlap banks/calibration/seen"
    out_rows = []
    Xf = lambda fr: b.pre.transform_numpy(data.loc[list(zip(fr._source, fr._row))].reset_index())
    Xs = b.pre.transform_numpy(seen)
    H = {}; Pr = {}
    for nm, X in (("tr", Xf(tr)), ("ev", Xf(ev)), ("cal", Xf(cal)), ("seen", Xs)):
        H[nm], Pr[nm] = forward(b.params, X)
    raw = {nm: fr[[c for c in data.columns if not c.startswith("_")]].to_numpy(float) if nm == "seen" else data.loc[list(zip(fr._source, fr._row))][[c for c in data.columns if not c.startswith("_")]].to_numpy(float)
           for nm, fr in (("tr", tr), ("ev", ev), ("cal", cal), ("seen", seen))}
    k = P["pipelines"]["F_federated_hidden_embedding"]["k"]; rho = P["pipelines"]["F_federated_hidden_embedding"]["rho"]; tgt = P["pipelines"]["F_federated_hidden_embedding"]["attribution_target"]
    yseen = seen._family.map(fidx).to_numpy(); yev = ev._family.map(fidx).fillna(-1).astype(int).to_numpy(); ycal = cal._family.map(fidx).to_numpy()
    cl = {"tr": tr._client.to_numpy(), "ev": ev._client.to_numpy(), "cal": cal._client.to_numpy(), "seen": seen._client.to_numpy()}
    is_cal = (seen._seen_role == "seen_cal").to_numpy()
    for prefix, kind in (("F", "F"), ("R", "R")):
        S = {nm: np.zeros(len(cl[nm])) for nm in cl}; pred_r, conf_r = {}, {}
        for c in range(K):
            if kind == "F":
                bank = H["tr"][cl["tr"] == c]; feats = H
            else:  # raw-feature pipeline: client-local imputation, signed log1p, z-score, 10-NN bank and vote
                Rtr = raw["tr"][cl["tr"] == c]; med = np.nanmedian(np.where(np.isinf(Rtr), np.nan, Rtr), 0)
                t = lambda x: np.sign(np.where(np.isfinite(x), x, med)) * np.log1p(np.abs(np.where(np.isfinite(x), x, med)))
                mu, sd = t(Rtr).mean(0), np.maximum(t(Rtr).std(0), 1e-6); feats = {nm: (t(raw[nm]) - mu) / sd for nm in raw}; bank = feats["tr"][cl["tr"] == c]
                nn = NearestNeighbors(n_neighbors=k).fit(bank); ytr = tr._family.map(fidx).to_numpy()[cl["tr"] == c]
            for nm in ("ev", "cal", "seen"):
                msk = cl[nm] == c
                if msk.any():
                    S[nm][msk] = kth(bank, feats[nm][msk], k)
                    if kind == "R":
                        ii = nn.kneighbors(feats[nm][msk])[1]; v = np.stack([np.bincount(ytr[r], minlength=len(known)) for r in ii]) / k
                        pred_r.setdefault(nm, np.zeros(len(cl[nm]), int))[msk] = v.argmax(1); conf_r.setdefault(nm, np.zeros(len(cl[nm])))[msk] = v.max(1)
        taus = np.array([calibrate_threshold(S["seen"][(cl["seen"] == c) & is_cal], rho) if ((cl["seen"] == c) & is_cal).any() else calibrate_threshold(S["seen"][is_cal], rho) for c in range(K)])
        Sn = {nm: S[nm] / taus[cl[nm]] for nm in S}
        if kind == "F":
            pe, ce_, ps, pc, cc_ = Pr["ev"].argmax(1), Pr["ev"].max(1), Pr["seen"].argmax(1), Pr["cal"].argmax(1), Pr["cal"].max(1)
        else:
            pe, ce_, ps, pc, cc_ = pred_r["ev"], conf_r["ev"], pred_r["seen"], pred_r["cal"], conf_r["cal"]
        ncal = Sn["cal"] > 1; tau_att = tau_attribution(cc_[ncal], (pc == ycal)[ncal], tgt)
        te = ~is_cal
        row.update(pipeline_endpoints(prefix, Sn["ev"], pe, ce_, yev, ev._family.to_numpy(), Sn["seen"][te], ps[te], yseen[te], (tau_att, None), known, P))
        for g in M["evaluation_groups"]:  # per-capture novelty detection rate (Benign: novelty false-positive rate)
            for suf, keep in (("", np.ones(len(ev), bool)), ("_nooverlap", ~ov)):
                gk = (ev._fine == g).to_numpy() & keep; row[f"cap__{g}__{prefix}_novel_rate{suf}"] = float((Sn["ev"][gk] > 1).mean()) if gk.any() else None
        out_rows += [pd.DataFrame(dict(pipeline=prefix, set="eval", _source=ev._source, _row=ev._row, _fine=ev._fine, _family=ev._family, score_norm=Sn["ev"], pred=pe, conf=ce_, tau_att=tau_att)),
                     pd.DataFrame(dict(pipeline=prefix, set="seen_test", _source=seen._source[te], _row=seen._row[te], _fine=seen._fine[te], _family=seen._family[te], score_norm=Sn["seen"][te], pred=ps[te], conf=np.nan, tau_att=tau_att))]
    pd.concat(out_rows).to_csv(d / "pipeline_rows.csv.gz", index=False)
    return row


# ------------------------------------------------------------------ analysis
def signflip_p(d, alternative):
    d = np.asarray(d, float); n = len(d)
    if n > 16:
        rng = np.random.default_rng(0); sg = rng.choice([-1, 1], (100000, n)); null = (sg * np.abs(d)).mean(1)
    else:
        sg = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T; null = (sg * np.abs(d)).mean(1)
    obs = d.mean()
    return float((np.sum(null >= obs - 1e-15) + (n > 16)) / (len(null) + (n > 16))) if alternative == "greater" else float((np.sum(null <= obs + 1e-15) + (n > 16)) / (len(null) + (n > 16)))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * ps[j])); adj[j] = run
    return adj


def analyse(P, mode, df):
    H = P["statistical_analysis_plan"]["primary_hypotheses"]; out = []
    piv = lambda sc, arm, col: df[(df.scenario == sc) & (df.arm == arm)].set_index("seed")[col]
    seeds = P["modes"][mode]["seeds"]
    for hid, h in H.items():
        if h["type"] == "paired_difference":
            per = []
            for sc in h["scenarios"]:
                a = piv(sc, h["arm"], h["metric"]).reindex(seeds); b = piv(sc, h["comparator"], h["metric"]).reindex(seeds)
                # worst case for the candidate: missing candidate -> 0; missing comparator -> comparator's best observed value
                a = a.fillna(0.); b = b.fillna(b.max())
                per.append((a - b).to_numpy())
            d = np.mean(per, axis=0); null = h["null_value"]; x = d - null
        else:
            v = piv(h["scenarios"][0], h["arm"], h["metric"]).reindex(seeds)
            v = v.fillna(h["worst_case_if_missing"]); d = v.to_numpy(); x = (d - h["null_value"]) * (1 if h["alternative"] == "greater" else -1)
        n = len(x); se = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        tp = float(stats.t.sf(x.mean() / se, n - 1)) if se and se > 0 else (0. if x.mean() > 0 else 1.)
        ci = stats.t.interval(.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std() > 0 else (d.mean(), d.mean())
        out.append(dict(hypothesis=hid, statement=h["statement"], estimate=float(d.mean()), ci95_low=float(ci[0]), ci95_high=float(ci[1]), n_seeds=n,
                        dz=float(x.mean() / x.std(ddof=1)) if n > 1 and x.std() > 0 else None, p_t_one_sided=tp, p_signflip_one_sided=signflip_p(x, "greater")))
    r = pd.DataFrame(out); r["p_holm"] = holm(r.p_t_one_sided); r["reject_H0_at_0.05"] = r.p_holm < P["statistical_analysis_plan"]["alpha_familywise"]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["rehearsal", "confirm"], required=True)
    ap.add_argument("--step", choices=["run", "evaluate", "analyse", "all"], default="all"); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    P = load_plan(a.mode); O = out_dir(P, a.mode); O.mkdir(parents=True, exist_ok=True); js = jobs(P, a.mode)
    if a.step in ("run", "all"):
        with open(O / "COMMANDS.txt", "a", encoding="utf8") as fh:
            fh.writelines(subprocess.list2cmdline(c) + "\n" for _, c in js)
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(run_one, js))
        (O / "FAILURES.json").write_text(json.dumps([str(d) for d, rc in res if rc], indent=1)); print("runs", len(res), "failures", sum(rc != 0 for _, rc in res), flush=True)
    if a.step in ("evaluate", "all"):
        build_eval_cache(P, a.mode, O)
        ev = [(d, d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1]), P, a.mode, d.parent.name in P["pipeline_scenarios"])
              for d, _ in js if (d / "metrics.json").exists()]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(evaluate_run, ev))
        pd.DataFrame(rows).to_csv(O / "endpoints_per_run.csv", index=False)
    if a.step in ("analyse", "all"):
        df = pd.read_csv(O / "endpoints_per_run.csv"); r = analyse(P, a.mode, df); r.to_csv(O / "primary_hypotheses.csv", index=False)
        num = df.select_dtypes("number").columns.drop("seed")
        sec = df.groupby(["scenario", "arm"])[list(num)].agg(["mean", "std", "count"]); sec.columns = ["_".join(c) for c in sec.columns]
        und = df.groupby(["scenario", "arm"])[[c for c in df.columns if c.endswith("_attr_undefined")]].sum() if any(c.endswith("_attr_undefined") for c in df.columns) else None
        sec = sec.join(und.add_suffix("_count")) if und is not None else sec
        sec.reset_index().to_csv(O / "secondary_summary.csv", index=False); print(r.to_string())


if __name__ == "__main__":
    main()
