"""Execute the complete smoke protocol (configs/smoke.json) and write runs/smoke_<stamp>/SMOKE_SUMMARY.{json,md}.

Every stage is a separate subprocess; its exact command, exit code and wall time are recorded.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(stage, cmd, log_dir, stages):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, encoding="utf8", errors="replace")
    (log_dir / f"{stage}.log").write_text(f"$ {' '.join(map(str, cmd))}\n\n{r.stdout}\n--- stderr ---\n{r.stderr}", encoding="utf8")
    stages.append(dict(stage=stage, command=[str(c) for c in cmd], exit_code=r.returncode, seconds=round(time.time() - t0, 2)))
    print(f"{stage}: exit {r.returncode} ({time.time() - t0:.1f}s)", flush=True)
    return r.returncode


def same_npz(a, b, keys=None):
    A, B = np.load(a), np.load(b)
    if keys is None:  # whole-bundle comparison: key sets must match too
        return set(A.files) == set(B.files) and all(np.array_equal(A[k], B[k]) for k in A.files)
    # selected-key comparison (e.g. trained parameters only): other keys such as
    # prototype statistics may legitimately differ between score modes
    return all(k in A.files and k in B.files and np.array_equal(A[k], B[k]) for k in keys)


def main():
    cfg = json.loads((PROJECT / "configs/smoke.json").read_text())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = PROJECT / "runs" / f"smoke_{stamp}"; logs = out / "logs"; logs.mkdir(parents=True)
    stages = []
    root = os.environ.get(cfg["data"]["raw_root_env"], cfg["data"]["raw_root_default"])
    (out / "pip_freeze.txt").write_text(subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    run("00_static_compileall", [PY, "-m", "compileall", "-q", "fedopenid", "baselines", "scripts", "tests"], logs, stages)
    run("01_pip_check", [PY, "-m", "pip", "check"], logs, stages)
    run("02_pytest_unit_integration_golden", [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"], logs, stages)
    d = cfg["data"]
    rc = run("05_verify_raw_rows_and_cache", [PY, "scripts/verify_dev_cache.py", "--data", root, "--manifest", d["manifest"], "--cache", d["cache"],
                                               "--source-sha256", d["source_sha256"], "--out", str(out / "data_verification.json")], logs, stages)
    if rc != 0:
        raise SystemExit("Data verification failed; no model was run")
    data_args = ["--prepared-dev", d["cache"], "--manifest", d["manifest"], "--subsample-per-role-family", str(d["subsample_per_role_family"])]
    for name, extra in cfg["federated_variants"].items():
        run(f"10_{name}", [PY, "scripts/train_federated.py"] + data_args + cfg["common"] + extra + ["--out", str(out / name)], logs, stages)
    for name, b in cfg["baselines"].items():
        run(f"20_{name}", [PY, "scripts/run_baseline.py", "--model", b["model"], "--prepared-dev", d["cache"], "--manifest", d["manifest"],
                           "--assignment-from", str(out / b["assignment_from"]), "--development",
                           "--seed", "42", "--rho", "0.05"] + b["args"] + ["--out", str(out / name)], logs, stages)
    runs = [n for n in list(cfg["federated_variants"]) + list(cfg["baselines"]) if (out / n / "metrics.json").exists()]
    run("30_independent_metric_recomputation", [PY, "scripts/recompute_metrics.py"] + [str(out / n) for n in runs] + ["--out", str(out / "metric_recomputation.csv")], logs, stages)
    fx = out / "synthetic_ciciomt2024_fixture"
    run("40_make_synthetic_ciciomt2024_fixture", [PY, "scripts/make_synthetic_ciciomt2024.py", "--out", str(fx)], logs, stages)
    ext = [PY, "scripts/external_inference.py", "--bundle", str(out / "fedopenid_full_prototype"), "--iomt-root", str(fx)]
    run("41_external_inference_interface_synthetic_train_split", ext + ["--split", "train", "--allow-provisional-schema", "--out", str(out / "external_interface_synthetic")], logs, stages)
    rc = run("42_external_test_split_refused_without_authorisation", ext + ["--split", "test", "--allow-provisional-schema", "--out", str(out / "external_refusal_check")], logs, stages)
    stages[-1]["expected_nonzero"] = True
    # cross-run verification
    v = {}
    fed = [n for n in cfg["federated_variants"] if (out / n / "model.npz").exists()]
    ref = out / "fedopenid_full_prototype"
    v["determinism_identical_seed_all_arrays"] = same_npz(ref / "model.npz", out / "fedopenid_full_prototype_repeat" / "model.npz")
    pa, pb = pd.read_csv(ref / "predictions.csv"), pd.read_csv(out / "fedopenid_full_prototype_repeat" / "predictions.csv")
    v["determinism_identical_predictions"] = bool(pa.equals(pb))
    v["softmax_vs_prototype_identical_trained_parameters"] = same_npz(ref / "model.npz", out / "fedopenid_full_softmax" / "model.npz", keys=[f"arr_{i}" for i in range(4)])
    assign = {n: pd.read_csv(out / n / "client_assignment.csv") for n in fed if "known_only" not in n}
    v["identical_client_assignment_open_set_runs"] = all(x.equals(assign["fedopenid_full_prototype"]) for x in assign.values())
    ko = {n: pd.read_csv(out / n / "client_assignment.csv") for n in fed if "known_only" in n}
    v["identical_client_assignment_known_only_runs"] = all(x.equals(ko["known_only_federated"]) for x in ko.values()) if ko else None
    v["identical_initialisation_all_federated_runs"] = all(same_npz(ref / "initial_model.npz", out / n / "initial_model.npz") for n in fed)
    pre = {n: pd.read_csv(out / n / "preprocessing_initial_rows.csv") for n in fed if "known_only" not in n}
    v["identical_preprocessing_rows_open_set_runs"] = all(x.equals(pre["fedopenid_full_prototype"]) for x in pre.values())
    checks = {n: json.loads((out / n / "protocol_checks.json").read_text()) for n in runs}
    v["all_protocol_checks_pass"] = all(all(val is not False for val in c.values()) for c in checks.values())
    v["weights_sum_to_one_all_federated"] = all(c.get("weights_sum_to_one", True) for c in checks.values())
    v["bundle_reload_identical_all"] = all(c.get("reloaded_bundle_predictions_identical", c.get("reloaded_model_predictions_identical")) for c in checks.values())
    v["no_test_rows_loaded"] = all(not pd.read_csv(out / n / "client_assignment.csv")["_split"].eq("test").any() for n in fed)
    v["external_test_refused"] = rc != 0
    summary_rows = []
    for n in runs:
        m = json.loads((out / n / "metrics.json").read_text())
        rr = json.loads((out / n / "run_record.json").read_text())
        summary_rows.append(dict(run=n, execution=m.get("execution"), ablation=m.get("ablation"), score=m.get("score_mode", "softmax"),
                                 known_only=m.get("known_only", False), n_eval=m["n_evaluated"], known_acc=m["known_accuracy"],
                                 known_macro_f1=m["known_macro_f1_before_rejection"], known_reject=m["known_rejection_rate"],
                                 unknown_recall=m["unknown_recall"], unknown_auroc=m["unknown_auroc"], benign_alert=m["benign_alert_rate"],
                                 exit_code=rr["exit_code"], runtime_s=rr.get("runtime_seconds")))
    table = pd.DataFrame(summary_rows); table.to_csv(out / "smoke_results.csv", index=False)
    ok_stages = all((s["exit_code"] == 0) != bool(s.get("expected_nonzero")) for s in stages)
    first = json.loads((ref / "run_record.json").read_text())
    summary = dict(output_directory=str(out), started=stamp, stages=stages, all_stages_as_expected=ok_stages, verification=v,
                   all_verifications_pass=all(x is not False for x in v.values()),
                   code_tree_sha256=first["code_tree_sha256"], data_provenance=first["data_provenance"],
                   sample_counts=json.loads((ref / "run_record.json").read_text())["sample_counts"],
                   disclaimer="Smoke-test values verify execution only; they are not publication results.")
    (out / "SMOKE_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print(table.to_string(index=False)); print(json.dumps(v, indent=1))
    print("SMOKE PASS" if ok_stages and summary["all_verifications_pass"] else "SMOKE FAIL")
    return 0 if ok_stages and summary["all_verifications_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
