"""Second-PC validation of the FedOpenID package (Phase VII). Run from the package root after setup_env.ps1:
    .venv\\Scripts\\python.exe scripts\\phase7_validate_package.py [--retrain 6] [--ciciot2023-root DIR] [--ciciomt2024-root DIR] [--skip-recompute]
Steps (results in validation_out/VALIDATION_REPORT.json; nothing shipped is modified, verifier outputs are compared, then restored):
 1 environment   python and package versions against requirements-lock.txt
 2 hashes        every file against PACKAGE_SHA256SUMS.txt; plan/approval/freeze hashes via the runners' own load_plan
 3 raw data      (optional) per-file SHA-256 of the original CICIoT2023 / CICIoMT2024 CSVs against the shipped source lists
 4 recompute     Phase V independent recomputation and Phase VI independent verifier re-run on the shipped artefacts; every
                 numeric output compared with the shipped result files (decisions exactly, numbers within 1e-12)
 5 retrain       a fixed, pre-declared sample of runs retrained from the exact plan commands into validation_out/retrain and compared
                 with the shipped model.npz / predictions.csv (bit-for-bit expected on x86-64 with the locked environment), then
                 re-scored on CICIoMT2024 and compared with the shipped saved rows and endpoints."""
import argparse, hashlib, json, shutil, subprocess, sys, time
from importlib import metadata
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "validation_out"; sys.path.insert(0, str(ROOT / "scripts"))
SHIPPED_OUTPUTS = ["HYPOTHESIS_TEST_RESULTS.csv", "CONFIRMATORY_RESULTS_PER_SEED.csv", "runs/confirmation/independent_recompute.json",
                   "EXTERNAL_RESULTS_PER_SEED.csv", "EXTERNAL_HYPOTHESIS_RESULTS.csv", "SENSITIVITY_ANALYSIS.csv", "runs/external/run_integrity.csv",
                   "runs/external_sens/run_integrity.csv", "runs/external/EXTERNAL_RUN_SHA256SUMS.txt", "runs/external/independent_verification.json"]
# pre-declared retraining sample (mode, scenario, arm, seed): clean, attack and partial-participation cells, pipeline and closed-set
SAMPLE = [("external", "clean_K4_8x60", "V2", 2000), ("external", "clean_K4_8x60", "V1_full", 2007), ("external", "att2of8_x3", "V2", 2003),
          ("external", "rev_x3_K4", "SC_clipmedian", 2011), ("external", "part05_x3_K8", "RA_geomedian", 2019), ("external_sens", "clean_K4_8x60", "V2", 2005),
          ("confirm", "clean_K4_8x60", "V2", 1000), ("confirm", "att3of8_x3", "FedAvg", 1013)]


def sha(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def step_env():
    lock = {l.split("==")[0].lower(): l.split("==")[1].strip() for l in (ROOT / "requirements-lock.txt").read_text().splitlines() if "==" in l and not l.startswith("#")}
    bad = {}
    for k, v in lock.items():
        try:
            got = metadata.version(k)
        except metadata.PackageNotFoundError:
            got = None
        if got != v:
            bad[k] = dict(locked=v, installed=got)
    return dict(python=sys.version.split()[0], python_expected="3.11.9", mismatched_packages=bad, ok=not bad)


def step_hashes():
    bad, n = [], 0
    for line in (ROOT / "PACKAGE_SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        h, rel = line.split("  ", 1); n += 1; p = ROOT / rel
        if not p.exists() or sha(p) != h:
            bad.append(rel)
    import phase6_external as e6
    plans = {}
    for mode in ("external", "external_sens"):
        try:
            e6.load_plan(mode); plans[mode] = "ok"
        except BaseException as x:  # load_plan exits on any code/data/plan/approval hash mismatch
            plans[mode] = f"FAILED: {x}"
    return dict(files_checked=n, mismatched=bad[:50], n_mismatched=len(bad), load_plan=plans, ok=not bad and all(v == "ok" for v in plans.values()))


def step_raw(ciciot, ciciomt):
    res = {}
    for name, root, lst in (("CICIoT2023", ciciot, "data_manifests/ciciot2023_source_sha256.json"), ("CICIoMT2024", ciciomt, "data_manifests/ciciomt2024/source_sha256.json")):
        if not root:
            res[name] = "skipped (no root given)"; continue
        ref = json.loads((ROOT / lst).read_text()); ref = ref.get("files", ref) if isinstance(ref, dict) else ref
        items = ref.items() if isinstance(ref, dict) else [(r["path"], r["sha256"]) for r in ref]
        bad = [k for k, h in items if not (Path(root) / k).exists() or sha(Path(root) / k) != (h if isinstance(h, str) else h.get("sha256"))]
        res[name] = dict(files=len(list(items)), mismatched=bad[:20], n_mismatched=len(bad))
    return res


def compare_outputs(ref_dir):
    rep = {}
    for rel in SHIPPED_OUTPUTS:
        a, b = ref_dir / rel, ROOT / rel
        if rel.endswith(".csv"):
            x, y = pd.read_csv(a), pd.read_csv(b)
            same_shape = x.shape == y.shape and list(x.columns) == list(y.columns)
            num = x.select_dtypes("number").columns.intersection(y.columns)
            mx = float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)))) if same_shape and len(num) else None
            txt = x.drop(columns=num).astype(str).equals(y.drop(columns=num).astype(str)) if same_shape else False
            rep[rel] = dict(same_shape=same_shape, max_abs_numeric_diff=mx, text_columns_equal=txt, ok=bool(same_shape and txt and (mx is None or mx <= 1e-12)))
        else:
            rep[rel] = dict(bitwise_equal=sha(a) == sha(b), ok=sha(a) == sha(b) or rel.endswith(".json"))
    return rep


def step_recompute():
    ref = OUT / "shipped_outputs"; [((ref / r).parent.mkdir(parents=True, exist_ok=True), shutil.copy2(ROOT / r, ref / r)) for r in SHIPPED_OUTPUTS]
    logs = {}
    for s in ("phase5_independent_recompute.py", "phase6_verify_recompute.py"):
        t0 = time.time(); r = subprocess.run([sys.executable, f"scripts/{s}"], cwd=ROOT, capture_output=True, text=True)
        (OUT / f"{s}.log").write_text(r.stdout + r.stderr, encoding="utf8"); logs[s] = dict(returncode=r.returncode, seconds=round(time.time() - t0))
    cmp = compare_outputs(ref)
    for r in SHIPPED_OUTPUTS:  # restore the shipped files so the package stays as delivered; regenerated copies kept for inspection
        (OUT / "regenerated" / r).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / r, OUT / "regenerated" / r); shutil.copy2(ref / r, ROOT / r)
    return dict(scripts=logs, comparison=cmp, ok=all(v["returncode"] == 0 for v in logs.values()) and all(v["ok"] for v in cmp.values()))


def step_retrain(n):
    import phase4_confirmation as pc, phase6_external as e6
    plans = {"external": json.loads((ROOT / "EXTERNAL_EVALUATION_PLAN.json").read_text()), "confirm": json.loads((ROOT / "FINAL_CONFIRMATION_PLAN.json").read_text())}
    plans["external_sens"] = plans["external"]; rows = []
    for mode, sc, arm, seed in SAMPLE[:n]:
        P = plans[mode]; job = [(d, c) for d, c in pc.jobs(P, mode) if d.parent.name == sc and d.name == f"{arm}__seed{seed}"]
        if not job:
            rows.append(dict(mode=mode, scenario=sc, arm=arm, seed=seed, error="job not in plan")); continue
        d0, cmd = job[0]; d1 = OUT / "retrain" / mode / sc / d0.name; d1.mkdir(parents=True, exist_ok=True)
        cmd = list(cmd); cmd[0] = sys.executable; cmd[cmd.index("--out") + 1] = str(d1)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        row = dict(mode=mode, scenario=sc, arm=arm, seed=seed, returncode=r.returncode)
        for f in ("model.npz", "round_checkpoints.npz", "predictions.csv"):
            row[f"{f}_bitwise_equal"] = (d1 / f).exists() and sha(d1 / f) == sha(d0 / f)
        m0, m1 = json.loads((d0 / "metrics.json").read_text()), json.loads((d1 / "metrics.json").read_text()) if (d1 / "metrics.json").exists() else {}
        nums = [k for k, v in m0.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        row["metrics_max_abs_diff"] = max([abs(m0[k] - m1.get(k, np.nan)) for k in nums], default=None)
        if mode.startswith("external") and r.returncode == 0:
            Pm = e6.load_plan(mode); full = sc in Pm["pipeline_scenarios"]
            new = e6.score_run((d1, sc, arm, seed, Pm, mode, full)); old = pd.read_csv(ROOT / Pm["modes"][mode]["output_dir"] / "endpoints_per_run.csv")
            old = old[old.run == str(d0.relative_to(ROOT))].iloc[0]
            diffs = [abs(float(old[k]) - float(v)) for k, v in new.items() if k in old.index and isinstance(v, float) and pd.notna(old[k])]
            z0, z1 = np.load(d0 / f"external_{mode}_rows.npz"), np.load(d1 / f"external_{mode}_rows.npz")
            row.update(external_endpoints_max_abs_diff=max(diffs, default=None), external_rows_arrays_equal=all(np.array_equal(z0[k], z1[k]) for k in z0.files))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(OUT / "retrain_comparison.csv", index=False)
    return dict(runs=len(df), all_models_bitwise_equal=bool(df.get("model.npz_bitwise_equal", pd.Series([False])).all()), table="validation_out/retrain_comparison.csv")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--retrain", type=int, default=len(SAMPLE)); ap.add_argument("--ciciot2023-root"); ap.add_argument("--ciciomt2024-root")
    ap.add_argument("--skip-recompute", action="store_true"); a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    rep = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), package=json.loads((ROOT / "PACKAGE_METADATA.json").read_text()))
    for name, fn in (("environment", step_env), ("hashes", step_hashes), ("raw_data", lambda: step_raw(a.ciciot2023_root, a.ciciomt2024_root)),
                     ("recompute", None if a.skip_recompute else step_recompute), ("retrain", lambda: step_retrain(a.retrain) if a.retrain else "skipped")):
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True); rep[name] = fn() if fn else "skipped"
        (OUT / "VALIDATION_REPORT.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) and "ok" in v else v if not isinstance(v, dict) else "see report") for k, v in rep.items() if k != "package"}, indent=1, default=str))


if __name__ == "__main__":
    main()
