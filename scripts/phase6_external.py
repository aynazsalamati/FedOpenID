"""Phase VI external evaluation runner (EXTERNAL_EVALUATION_PLAN.json).

    --mode rehearsal : DEVELOPMENT ONLY. Models trained on CICIoT2023 (35-feature transfer schema); the "external" set is a stand-in
                       made of CICIoT2023 development val rows (known families) + dev_unknown BruteForce (stand-in novel family).
    --mode external / external_sens : LOCKED (primary 26-feature schema / predefined 34-feature sensitivity subset). Requires configs/EXTERNAL_APPROVAL.json containing the plan sha256. Scores the CICIoMT2024 official
                       test split (exec_cache_ciciomt2024_test). Training never uses CICIoMT2024; no threshold, scaler or bank is fitted on it.
Steps: train (engine jobs, CICIoT2023 only) -> score (per-run endpoints) -> analyse (X1-X5, Holm; reuses the Phase V statistics code).
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
import phase4_confirmation as pc  # noqa: E402  (jobs, run_one, assign_seen, tau_attribution, analyse: frozen Phase V code)
from fedopenid.scoring import calibrate_threshold  # noqa: E402

PLAN_F = PROJECT / "EXTERNAL_EVALUATION_PLAN.json"; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
_EXT = {}


def load_plan(mode):
    plan = json.loads(PLAN_F.read_text()); frozen = (PROJECT / "configs/EXTERNAL_EVALUATION_PLAN.sha256").read_text().split()[0]
    if sha(PLAN_F) != frozen:
        raise SystemExit("plan hash mismatch")
    for f, h in {**plan["freeze"]["code_sha256"], **plan["freeze"]["data_sha256"]}.items():
        if sha(PROJECT / f) != h:
            raise SystemExit(f"hash mismatch: {f}")
    if mode.startswith("external"):
        a = PROJECT / "configs/EXTERNAL_APPROVAL.json"
        if not a.exists() or json.loads(a.read_text()).get("plan_sha256") != frozen:
            raise SystemExit("EXTERNAL EVALUATION LOCKED: no approval file matching the frozen plan hash")
    return plan


def ext_frame(P, mode):
    if mode not in _EXT:
        m = P["modes"][mode]; d = pd.read_pickle(PROJECT / m["ext_cache"])
        if m.get("ext_roles"):
            d = d[d._split.isin(m["ext_roles"])]
        _EXT[mode] = d.sort_values("_order" if "_order" in d else ["_source", "_row"]).reset_index(drop=True)
    return _EXT[mode]


def free_ram_gb():
    """Available physical memory (Windows GlobalMemoryStatusEx; POSIX fallback via sysconf)."""
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong)]
        m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2 ** 30
    except Exception:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def gated_map(fn, items, workers, min_free_gb):
    """Execution-only scheduler (plan v2.1): same tasks and per-task code as ProcessPoolExecutor.map, but a new task is submitted only
    while available RAM >= min_free_gb (at least one task always runs). Results are returned in input order."""
    import time
    from concurrent.futures import FIRST_COMPLETED, wait
    out = [None] * len(items); pending = {}; i = 0
    with ProcessPoolExecutor(workers) as ex:
        while i < len(items) or pending:
            while i < len(items) and len(pending) < workers and (not pending or free_ram_gb() >= min_free_gb):
                pending[ex.submit(fn, items[i])] = i; i += 1
                time.sleep(2)  # let the new worker allocate before the next memory reading
            done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for f in done:
                out[pending.pop(f)] = f.result()
    return out


def jobs(P, mode):
    """Phase V job enumeration, restricted to the mode's predefined arm/scenario subset (sensitivity analysis)."""
    m = P["modes"][mode]; out = []
    for d, c in pc.jobs(P, mode):
        arm = d.name.rsplit("__seed", 1)[0]
        if (not m.get("scenarios_subset") or d.parent.name in m["scenarios_subset"]) and (not m.get("arms_subset") or arm in m["arms_subset"]):
            out.append((d, c))
    return out


def score_run(args):
    d, sc, arm, seed, P, mode, full = args
    from fedopenid.artifacts import Bundle
    from fedopenid.model import forward
    M = P["modes"][mode]; ext = ext_frame(P, mode); feats = M["schema_features"]
    m = json.loads((d / "metrics.json").read_text()); known = m["known_classes"]; fidx = {f: i for i, f in enumerate(known)}
    b = Bundle(d); assert list(b.pre.features) == feats, "model not trained on the frozen transfer schema"
    Xe = b.pre.transform_numpy(ext); He, Pe = forward(b.params, Xe); pe = Pe.argmax(1); pred = np.array(known)[pe]; fam = ext._family.to_numpy()
    row = dict(scenario=sc, arm=arm, seed=seed, run=str(d.relative_to(PROJECT)))
    A = M["known_attack_families"]; ka = np.isin(fam, A)
    for f in A:
        row[f"f1_{f}"] = float(f1_score(fam[ka], pred[ka], labels=[f], average="macro", zero_division=0))
    row["f1_known"] = float(np.mean([row[f"f1_{f}"] for f in A])); ben = fam == "Benign"
    row["benign_misclassified_closed"] = float((pred[ben] != "Benign").mean())
    for src in sorted(ext._source.unique()):  # per-file (per-capture) closed-set recall
        s = (ext._source == src).to_numpy()
        if fam[s][0] in known:
            row[f"file__{Path(src).name}__recall"] = float((pred[s] == fam[s][0]).mean())
    out = {"closed_pred": pe.astype(np.int8)}
    if full:
        data = pd.read_pickle(PROJECT / P["dev_cache"]).set_index(["_source", "_row"])
        seen = pd.read_csv(PROJECT / P["seen_holdout"], float_precision="round_trip")
        ca = pd.read_csv(d / "client_assignment.csv"); tr = ca[ca._split == "train"].reset_index(drop=True); cal = pd.read_csv(d / "calibration_scores.csv")
        seen["_client"] = pc.assign_seen(seen, ca, seed); K = int(tr._client.max()) + 1
        ce = np.random.default_rng(seed + 999).integers(0, K, len(ext))  # label-independent owner of each external row
        sub = lambda fr: data.loc[list(zip(fr._source, fr._row))].reset_index()
        frames = {"tr": sub(tr), "cal": sub(cal), "seen": seen, "ev": ext}
        H = {nm: forward(b.params, b.pre.transform_numpy(fr))[0] if nm != "ev" else He for nm, fr in frames.items()}
        Pr = {nm: forward(b.params, b.pre.transform_numpy(fr))[1] if nm != "ev" else Pe for nm, fr in frames.items()}
        raw = {nm: fr[feats].to_numpy(float) for nm, fr in frames.items()}
        cl = {"tr": tr._client.to_numpy(), "cal": cal._client.to_numpy(), "seen": seen._client.to_numpy(), "ev": ce}
        k = P["pipelines"]["k"]; rho = P["pipelines"]["rho"]; tgt = P["pipelines"]["attribution_target"]
        ycal = cal._family.map(fidx).to_numpy(); ytr = tr._family.map(fidx).to_numpy(); is_cal = (seen._seen_role == "seen_cal").to_numpy()
        for kind in ("F", "R"):
            S = {nm: np.zeros(len(cl[nm])) for nm in cl}; pr_, cf_ = {}, {}
            for c in range(K):
                if kind == "F":
                    fe = H
                else:
                    Rt = raw["tr"][cl["tr"] == c]; med = np.nanmedian(np.where(np.isinf(Rt), np.nan, Rt), 0)
                    t = lambda x: np.sign(np.where(np.isfinite(x), x, med)) * np.log1p(np.abs(np.where(np.isfinite(x), x, med)))
                    mu, sd = t(Rt).mean(0), np.maximum(t(Rt).std(0), 1e-6); fe = {nm: (t(raw[nm]) - mu) / sd for nm in raw}
                bank = fe["tr"][cl["tr"] == c]; nn = NearestNeighbors(n_neighbors=k).fit(bank)
                for nm in ("ev", "cal", "seen"):
                    msk = cl[nm] == c
                    if msk.any():
                        dist, ii = nn.kneighbors(fe[nm][msk]); S[nm][msk] = dist[:, -1]
                        if kind == "R":
                            v = np.stack([np.bincount(ytr[cl["tr"] == c][r], minlength=len(known)) for r in ii]) / k
                            pr_.setdefault(nm, np.zeros(len(cl[nm]), int))[msk] = v.argmax(1); cf_.setdefault(nm, np.zeros(len(cl[nm])))[msk] = v.max(1)
            taus = np.array([calibrate_threshold(S["seen"][(cl["seen"] == c) & is_cal], rho) if ((cl["seen"] == c) & is_cal).any()
                             else calibrate_threshold(S["seen"][is_cal], rho) for c in range(K)])
            Sn = {nm: S[nm] / taus[cl[nm]] for nm in S}
            pv, cv, pcal, ccal = (Pr["ev"].argmax(1), Pr["ev"].max(1), Pr["cal"].argmax(1), Pr["cal"].max(1)) if kind == "F" else (pr_["ev"], cf_["ev"], pr_["cal"], cf_["cal"])
            ncal = Sn["cal"] > 1; tau_att = pc.tau_attribution(ccal[ncal], (pcal == ycal)[ncal], tgt)
            nov = Sn["ev"] > 1; kn = np.isin(fam, known); nf, sf = M["novel_family"], M.get("secondary_novel_family")
            row[f"{kind}_tpr_novel"] = float(nov[fam == nf].mean())
            if sf:
                row[f"{kind}_tpr_secondary"] = float(nov[fam == sf].mean())
            row[f"{kind}_fpr_known_ext"] = float(nov[kn].mean())  # pooled over known-family rows (X5)
            row[f"{kind}_fpr_known_ext_macro"] = float(np.mean([nov[fam == f].mean() for f in sorted(set(fam[kn]))]))  # unweighted family mean
            for f in sorted(set(fam[kn])):
                row[f"{kind}_novel_rate_{f}"] = float(nov[fam == f].mean())
            row[f"{kind}_auroc_novel_vs_known"] = float(roc_auc_score(np.r_[np.ones((fam == nf).sum()), np.zeros(kn.sum())], np.r_[Sn["ev"][fam == nf], Sn["ev"][kn]]))
            row[f"{kind}_fpr_seen_ciciot2023"] = float((Sn["seen"][~is_cal] > 1).mean())
            yk = pd.Series(fam).map(fidx).to_numpy(); att = nov & kn & (cv >= tau_att); nk = nov & kn
            row[f"{kind}_attr_coverage_known"] = float(att[nk].mean()) if nk.any() else None
            row[f"{kind}_attr_selective_acc_known"] = float((pv[att] == yk[att]).mean()) if att.any() else None
            row[f"{kind}_attr_undefined"] = bool(not att.any()); row[f"{kind}_tau_att_finite"] = bool(np.isfinite(tau_att))
            row[f"{kind}_novel_flag_on_novel_attributed"] = float((nov & (fam == nf) & (cv >= tau_att)).sum() / max((nov & (fam == nf)).sum(), 1))
            out[f"{kind}_score_norm"] = Sn["ev"].astype(np.float32); out[f"{kind}_conf"] = cv.astype(np.float32); out[f"{kind}_pred"] = pv.astype(np.int8)
    np.savez_compressed(d / f"external_{mode}_rows.npz", **out)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["rehearsal", "rehearsal_sens", "external", "external_sens"], required=True)
    ap.add_argument("--step", choices=["train", "score", "analyse", "all"], default="all")
    ap.add_argument("--train-workers", type=int); ap.add_argument("--score-workers", type=int); ap.add_argument("--min-free-gb", type=float); a = ap.parse_args()
    P = load_plan(a.mode); X = dict(P["execution"]); O = PROJECT / P["modes"][a.mode]["output_dir"]; O.mkdir(parents=True, exist_ok=True)
    X.update({k: v for k, v in (("train_workers", a.train_workers), ("score_workers", a.score_workers), ("min_free_gb", a.min_free_gb)) if v is not None})
    if (O / "primary_hypotheses.csv").exists() and a.step == "all":
        print("analysis already complete; nothing to do"); return
    lock = O / "RUNNER.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"another runner holds {lock}; exiting without changes"); return
    os.write(fd, f"{os.getpid()}".encode()); os.close(fd)
    try:
        _main(a, P, X, O)
    finally:
        lock.unlink(missing_ok=True)


def _main(a, P, X, O):
    js = jobs(P, a.mode)
    if a.step in ("train", "all"):
        with open(O / "COMMANDS.txt", "a", encoding="utf8") as fh:
            fh.writelines(__import__("subprocess").list2cmdline(c) + "\n" for _, c in js)
        with ThreadPoolExecutor(X["train_workers"]) as ex:
            res = list(ex.map(pc.run_one, js))
        (O / "FAILURES.json").write_text(json.dumps([str(d) for d, rc in res if rc], indent=1)); print("runs", len(res), "failures", sum(rc != 0 for _, rc in res), flush=True)
    if a.step in ("score", "all"):
        ev = [(d, d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1]), P, a.mode, d.parent.name in P["pipeline_scenarios"])
              for d, _ in js if (d / "metrics.json").exists() and (d / "protocol_checks.json").exists()
              and all(v for v in json.loads((d / "protocol_checks.json").read_text()).values() if isinstance(v, bool))]  # failed runs are never scored
        ev.sort(key=lambda e: not e[6])  # heavy pipeline runs first
        rows = gated_map(score_run, ev, X["score_workers"], X.get("min_free_gb", 0.0))
        pd.DataFrame(rows).to_csv(O / "endpoints_per_run.csv", index=False); print("scored", len(rows), "of", len(js), flush=True)
    if a.step in ("analyse", "all"):
        df = pd.read_csv(O / "endpoints_per_run.csv"); r = pc.analyse(P, a.mode, df); r.to_csv(O / "primary_hypotheses.csv", index=False)
        num = df.select_dtypes("number").columns.drop("seed"); sec = df.groupby(["scenario", "arm"])[list(num)].agg(["mean", "std", "count"])
        sec.columns = ["_".join(c) for c in sec.columns]; sec.reset_index().to_csv(O / "secondary_summary.csv", index=False); print(r.to_string())


if __name__ == "__main__":
    main()
