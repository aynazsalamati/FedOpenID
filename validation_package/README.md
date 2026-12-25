# FedOpenID: portable validation package (second-PC check)

This package lets a second Windows x86-64 PC check the Phase V (CICIoT2023 confirmation) and Phase VI (CICIoMT2024 external) results independently. It does so without access to the original machine, using the artefacts that produced the reported numbers.

## What the package holds

The package is built by `scripts/phase7_build_validation_package.py`.

| Item | Location in the package |
|---|---|
| Code at an exact commit | the tree itself (`git archive`); the commit is recorded in `PACKAGE_METADATA.json` |
| Environment | `setup_env.ps1`, `requirements-lock.txt` (CPython 3.11.9, pandas 2.3.3, CPU only) |
| Frozen plans, hashes, approvals | `FINAL_CONFIRMATION_PLAN.json`, `EXTERNAL_EVALUATION_PLAN.json` (v2.1), `configs/*APPROVAL.json`, `configs/EXECUTION_AMENDMENT_A1_MONITOR.json` |
| Dataset manifests and hash-pinned caches | `data_manifests/` (CICIoT2023 grouped dev / dev_seen / confirm; CICIoMT2024 test cache v2; raw-file SHA-256 lists) |
| Every run (1,760 + 1,760 + 480) | `runs/confirmation`, `runs/external`, `runs/external_sens` |
| Final results | `HYPOTHESIS_TEST_RESULTS.csv`, `EXTERNAL_HYPOTHESIS_RESULTS.csv`, the per-seed CSVs, `SENSITIVITY_ANALYSIS.csv`, reports |
| Hashes of all packaged files | `PACKAGE_SHA256SUMS.txt` |

Each run directory holds:
- `model.npz`, `round_checkpoints.npz`, `initial_model.npz`;
- `predictions.csv` (in-domain), plus the saved CICIoMT2024 external rows `external_*_rows.npz`;
- `metrics.json`, `protocol_checks.json`, `run_record.json`, `execution.log`.

The `full` tier also includes per-run client assignments and calibration scores.

**Raw datasets are not included.** Download them from the publishers (Canadian Institute for Cybersecurity, University of New Brunswick):
- **CICIoT2023:** the per-pcap CSV release.
- **CICIoMT2024:** the WiFi_and_MQTT attack CSVs, train and test.

Step 3 of the validator verifies them against the shipped per-file SHA-256 lists. The checks in steps 2, 4 and 5 do not need them: the hash-pinned caches are included.

## Run it

```powershell
# 1. environment (Python 3.11.x via the py launcher)
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1

# 2. full validation (about 1 h on a 16-thread CPU; about 4 GB RAM)
.venv\Scripts\python.exe scripts\phase7_validate_package.py

# optional: also verify the raw CSVs
.venv\Scripts\python.exe scripts\phase7_validate_package.py --ciciot2023-root D:\data\CICIoT2023 --ciciomt2024-root D:\data\CICIoMT2024

# quick check (hashes and 2 retrained runs, no recomputation)
.venv\Scripts\python.exe scripts\phase7_validate_package.py --skip-recompute --retrain 2
```

The results go to `validation_out\VALIDATION_REPORT.json` and `validation_out\retrain_comparison.csv`. The validator restores every shipped result file it regenerates. Regenerated copies are kept under `validation_out\regenerated\`.

## What each step checks

| Step | Check | Pass criterion |
|---|---|---|
| environment | Python and every package version against the lock | all equal |
| hashes | every file against `PACKAGE_SHA256SUMS.txt`; plan, code-freeze, data and approval hashes through the runners' own `load_plan` | 0 mismatches |
| raw_data | original CSVs against the source SHA-256 lists (optional) | 0 mismatches |
| recompute | `phase5_independent_recompute.py` and `phase6_verify_recompute.py` re-run on the shipped artefacts; outputs compared with the shipped result files | text columns equal, numbers within 1e-12, all hypothesis decisions identical |
| retrain | 8 pre-declared runs retrained from the exact plan commands, then re-scored on CICIoMT2024 | `model.npz` and `predictions.csv` bit-for-bit equal; saved external arrays equal; endpoints equal |

The 8 retrained runs are:
- **External:** V2, V1_full, SC_clipmedian and RA_geomedian, covering clean, attack and partial-participation scenarios;
- **Sensitivity:** one V2 run;
- **Confirmation:** V2 and FedAvg.

### Interpreting a retrain mismatch

On the original machine, training is bit-reproducible (legacy equivalence, Phase V cache equivalence, Phase VI v2.1 equivalence). Bit-for-bit equality on a different CPU is expected only with the locked environment and `OMP_NUM_THREADS=1`. A mismatch with metric differences around 1e-12 or less points to floating-point or BLAS differences between machines, not a result error. In that case report both the hashes and the metric differences.

### Known, documented non-identity

Novelty scores are saved as float32, but the runner thresholded float64 scores. Rows whose float64 score is in (1, 1 + 6e-8] are stored as exactly 1.0. Recomputation from the saved rows therefore differs from the reported value by at most 4.7e-4 on a few novelty rates. No X1–X5 decision is affected (`runs/phase7/precision/summary.json`). Step 4 marks these differences in `independent_verification.json`. They are expected.

## Building the package (original PC)

```powershell
.venv\Scripts\python.exe scripts\phase7_build_validation_package.py --out <VALIDATION_PACKAGE> --tier core --dry-run
.venv\Scripts\python.exe scripts\phase7_build_validation_package.py --out <VALIDATION_PACKAGE> --tier core
```

The builder refuses to run if tracked files have uncommitted changes, so the packaged code always equals a recorded commit.
