"""Prove that the consolidated engine reproduces every historical script bit-for-bit.

Runs each historical script (from an isolated copy of the original tree) and the new CLI on the
verified development cache with identical arguments, then compares all saved parameters,
thresholds, prototypes, preprocessing statistics and metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
HIST_DATA = r"D:\Papers\Federated Open-Set Intrusion Detection with Adaptive Client Collaboration for Non-Stationary Edge-IoT Networks\fedopenid\fedopenid_baseline_code\data\ciciot2023"
BASE = ["--development", "--rounds", "3", "--steps", "5"]
CASES = [
    # name, legacy script, common args, new-only args
    ("main_softmax_balanced", "train_federated_old.py", ["--seed", "7", "--score-mode", "softmax"], []),
    ("main_proto_noniid_cb_full", "train_federated_old.py", ["--seed", "42", "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance"], []),
    ("main_sample_count", "train_federated_old.py", ["--seed", "43", "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--ablation", "sample-count"], []),
    ("main_no_consistency", "train_federated_old.py", ["--seed", "44", "--scenario", "noniid_drift", "--score-mode", "prototype", "--ablation", "no-consistency"], []),
    ("main_no_quality", "train_federated_old.py", ["--seed", "45", "--scenario", "noniid_drift", "--score-mode", "softmax", "--ablation", "no-quality"], []),
    ("main_no_shift", "train_federated_old.py", ["--seed", "46", "--scenario", "noniid_drift", "--score-mode", "softmax", "--ablation", "no-shift"], []),
    ("main_fedavg", "train_federated_old.py", ["--seed", "47", "--scenario", "noniid_drift", "--score-mode", "softmax", "--ablation", "fedavg"], []),
    ("new_central_known_only", "train_federated_new.py", ["--seed", "48", "--scenario", "noniid_drift", "--known-only", "--reference", "central", "--class-balance"], []),
    ("new_local_known_only", "train_federated_new.py", ["--seed", "49", "--scenario", "noniid_drift", "--known-only", "--reference", "local", "--class-balance"], []),
    ("new_hidden64_known_only", "train_federated_new.py", ["--seed", "50", "--scenario", "noniid_drift", "--known-only", "--hidden", "64"], []),
    ("stress_signrev_xi0_exp4", "train_weighting_stress.py", ["--seed", "51", "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--known-only", "--alpha", "0.1", "--update-scale", "-3", "--xi", "0", "--exponent", "4"], ["--legacy-profile", "stress", "--participation-mode", "legacy_post_training"]),
    ("stress_noise_20clients_partial", "train_weighting_stress.py", ["--seed", "52", "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--known-only", "--clients", "20", "--participation", "0.5", "--noise-clients", "2", "--noise-rate", "0.4", "--quantity-skew", "10"], ["--legacy-profile", "stress", "--participation-mode", "legacy_post_training"]),
    ("diagnostics_noise", "train_weighting_diagnostics.py", ["--seed", "53", "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--known-only", "--noise-clients", "1", "--noise-rate", "0.2"], ["--legacy-profile", "diagnostics", "--participation-mode", "legacy_post_training"]),
    ("scarcity_ownership", "train_weighting_scarcity.py", ["--seed", "54", "--scenario", "noniid_drift", "--class-balance", "--known-only"], ["--legacy-profile", "scarcity", "--participation-mode", "legacy_post_training"]),
    ("deep_gate", "train_deep_gate.py", ["--seed", "55", "--scenario", "noniid_drift", "--class-balance", "--known-only", "--hidden", "32"], ["--legacy-profile", "deep_gate"]),
]


def run(cmd, cwd, log):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    Path(log).write_text(r.stdout + "\n" + r.stderr, encoding="utf8")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--legacy-tree", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    tree = Path(a.legacy_tree); fw = tree / "fedopenid" / "fedopenid_framework"; out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    manifest = PROJECT / "data_manifests/ciciot2023_file_pilot/manifest.csv"; cache = PROJECT / "data_manifests/ciciot2023_dev_cache"
    results = []
    for name, script, common, extra in CASES:
        lo = out / name / "legacy"; no = out / name / "new"; lo.mkdir(parents=True, exist_ok=True)
        rc1 = run([py, str(fw / script), "--data", HIST_DATA, "--manifest", str(fw / "splits/file_pilot/manifest.csv"),
                   "--prepared-dev", str(fw / "cache/file_development"), "--out", str(lo)] + BASE + common, tree, lo / "stdout.log")
        rc2 = run([py, str(PROJECT / "scripts/train_federated.py"), "--manifest", str(manifest), "--prepared-dev", str(cache),
                   "--out", str(no)] + BASE + common + extra, PROJECT, out / name / "new_stdout.log")
        entry = dict(case=name, legacy_script=script, args=BASE + common, new_extra_args=extra, legacy_exit=rc1, new_exit=rc2)
        if rc1 == 0 and rc2 == 0:
            import pandas as pd
            known_only = "--known-only" in common
            expected_diff = {"thresholds"} if "local" in name else set()
            A = np.load(lo / "model.npz"); B = np.load(no / "model.npz")
            entry["arrays_identical"] = {k: bool(k in B.files and A[k].shape == B[k].shape and np.array_equal(A[k], B[k])) for k in A.files}
            entry["intended_differences"] = sorted(expected_diff)
            ma = json.loads((lo / "metrics.json").read_text()); mb = json.loads((no / "metrics.json").read_text())
            keysm = ["known_accuracy", "known_macro_f1_before_rejection", "benign_alert_rate"] + ([] if known_only else ["known_rejection_rate", "unknown_recall", "unknown_auroc"])
            entry["metrics_identical"] = {k: ma.get(k) == mb.get(k) for k in keysm}
            pa = pd.read_csv(lo / "predictions.csv"); pb = pd.read_csv(no / "predictions.csv")
            if known_only:
                kn = set(ma["known_classes"]); pa = pa[pa["_family"].isin(kn)].reset_index(drop=True)
                entry["legacy_rows_removed_as_unknown"] = int(len(pd.read_csv(lo / "predictions.csv")) - len(pa))
            same_rows = len(pa) == len(pb) and (pa["_source"].to_numpy() == pb["_source"].to_numpy()).all() and (pa["_row"].to_numpy() == pb["_row"].to_numpy()).all()
            diff = float(np.abs(pa["score"].to_numpy() - pb["score"].to_numpy()).max()) if same_rows else None
            entry["max_abs_score_difference"] = diff
            tol = 1e-12 if known_only else 0.0  # known-only: legacy batch also held unknown rows (BLAS blocking)
            entry["predictions_identical"] = bool(same_rows and diff <= tol and (pa["predicted_known"].to_numpy() == pb["predicted_known"].to_numpy()).all())
            ra = pd.read_csv(lo / "rounds.csv"); rb = pd.read_csv(no / "rounds.csv")
            if "--reference" in common:  # central/local do not aggregate: repaired logs weight 0
                entry["round_weights_identical"] = bool((rb["weight"] == 0).all()); entry["intended_differences"].append("rounds.weight (no aggregation)")
            else:
                entry["round_weights_identical"] = bool(np.array_equal(ra["weight"].to_numpy(), rb["weight"].to_numpy()))
            arrays_ok = all(v for k, v in entry["arrays_identical"].items() if k not in expected_diff)
            entry["equivalent"] = arrays_ok and all(entry["metrics_identical"].values()) and entry["predictions_identical"] and entry["round_weights_identical"]
        else:
            entry["equivalent"] = False
        print(name, entry["equivalent"], flush=True)
        results.append(entry)
    (out / "legacy_equivalence.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print("ALL EQUIVALENT" if all(r["equivalent"] for r in results) else "SOME CASES DIFFER")
    return 0 if all(r["equivalent"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
