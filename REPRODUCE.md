# Reproducing the repaired FedOpenID results

## 0. Final study: Phase V (CICIoT2023) and Phase VI (CICIoMT2024)

This section supersedes the historical V1 instructions in §§1–8 below for the final results. Those sections are kept as a record.

| Step | Command (PowerShell, from the project root) |
|---|---|
| Environment | `powershell -ExecutionPolicy Bypass -File .\setup_env.ps1` (Python 3.11.9, `requirements-lock.txt`, pandas 2.3.3) |
| Data | Follow `DATA_RESTORE.md`: download, rebuild the caches, then `load_plan` hash check |
| Exact source version | Follow `VERSIONS.md`. Phase V ran on `78d26ab` (72 runs on the `ab68498` engine); Phase VI on `123bb36`. The engine is unchanged since `20564a8`. |
| Phase V runs and analysis | `.venv\Scripts\python.exe scripts\phase4_confirmation.py --mode confirm --step all --workers 8` → `runs/confirmation/` |
| Phase V independent check | `.venv\Scripts\python.exe scripts\phase5_independent_recompute.py`, then `scripts\phase5_verify_runs.py` |
| Phase VI runs, scoring and analysis | `.venv\Scripts\python.exe scripts\phase6_external.py --mode external --step all`, then `--mode external_sens` → `runs/external/`, `runs/external_sens/` |
| Phase VI independent check | `.venv\Scripts\python.exe scripts\phase6_verify_recompute.py` |
| Figures and tables | `scripts\phase5_figures_tables.py`, `scripts\phase6_figures_tables.py` |
| Post-hoc supplement (not confirmatory) | `scripts\phase9_posthoc_supplement.py`, `scripts\phase9_source_snapshots.py --out <dir>` |
| Second-machine validation | `validation_package/README.md` (`scripts\phase7_validate_package.py`) |

**Notes:**
- **Use a fresh output folder.** Runners skip or resume completed outputs (for example, `phase6_external.py` stops if its analysis already exists). For a full independent rerun, use a fresh clone or move the old `runs/` folder aside.
- **Frozen inputs are checked first.** `load_plan` verifies the plan, approval, cache and script hashes before anything runs, and any mismatch aborts.
- **Do not change test-set settings.** Never edit thresholds, plans or schemas to rerun against the test sets: the confirmatory results are frozen.
- **Runtime:**
  - Phase VI measured about 27 min of training plus about 2 h 50 min of scoring on a 16-thread CPU (`PHASE6_FINAL_REPORT.md` §6).
  - For Phase V, the measured cost per run was 13 s with the execution cache (`runs/phase5/exec_equivalence/equivalence.json`).

Run every command from the project root (`FedOpenID_repaired/`) in PowerShell on Windows.
Inside Git Bash, replace `.venv\Scripts\python.exe` with `./.venv/Scripts/python.exe`.
Every run writes `run_record.json`. It holds the command, exit code, seed, config, code-tree SHA-256, environment, data/manifest hashes, sample counts, runtime and output directory.

This file covers the **repaired code only**. The original `REPRODUCE.md` cited by the manuscript was not found, see `AUDIT_REPORT.md` §6.

## 1. Environment (once)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

This needs Python 3.11 or 3.12 (via the `py` launcher) and creates `.venv`. It installs `requirements-lock.txt` (exact versions), falling back to `requirements.txt`, then runs `pip check`. Everything runs on CPU, and PyTorch is not used.
**Do not upgrade pandas to 3.x**, because it breaks the historical manifest row hashes (AUDIT_REPORT D-2).

## 2. Data

| Dataset | Location | Status |
|---|---|---|
| CICIoT2023 per-pcap CSV release | any folder; pass `--data` or set `$env:FEDOPENID_CICIOT2023_ROOT` (default in `configs/smoke.json`) | verified (`DATASET_AUDIT.json`) |
| Historical manifest | `data_manifests/ciciot2023_file_pilot/manifest.csv` (sha256 `eab06b95…`) | 34,000/34,000 rows verified |
| Development cache | `data_manifests/ciciot2023_dev_cache/` (sha256 `a92a9e6b…`) | cell-identical to raw |
| Source-file hashes | `data_manifests/ciciot2023_source_sha256.json` | 310 files |
| CICIoMT2024 WiFi_and_MQTT CSV | `data/external/CICIoMT2024/{train,test}/` | **not acquired**: see §6 |

Full-release audit (about 8 minutes, reads 8.9 GB):

```powershell
.venv\Scripts\python.exe -I scripts\audit_ciciot2023_release.py --root $env:FEDOPENID_CICIOT2023_ROOT --manifest data_manifests\ciciot2023_file_pilot\manifest.csv --out runs\dataset_audit\ciciot2023
.venv\Scripts\python.exe -I scripts\audit_manifest.py --help      # leakage / duplicate / shortcut screen of the manifest
.venv\Scripts\python.exe -I scripts\verify_dev_cache.py --data $env:FEDOPENID_CICIOT2023_ROOT --manifest data_manifests\ciciot2023_file_pilot\manifest.csv --cache data_manifests\ciciot2023_dev_cache --source-sha256 data_manifests\ciciot2023_source_sha256.json --out runs\dataset_audit\ciciot2023\dev_cache_verification.json
```

## 3. Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

Expected result: 63 passed. The tests cover unit numerics (including finite-difference gradients), schema and label mapping, synthetic CICIoT2023 and CICIoMT2024 integration, the CICIoMT2024 inventory, and golden equality with the historical `seed_42` runs.

## 4. Smoke protocol (the current stage)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_smoke.ps1
```

This runs `scripts/run_smoke.py` with `configs/smoke.json` and writes `runs/smoke_<timestamp>/`. Stages, in order:
1. compileall, pip check, pytest
2. one-time verification of the raw rows and cache (stage 05)
3. 13 federated, central and local variants, then 2 centralized baselines
4. independent metric recomputation from the prediction files
5. synthetic CICIoMT2024 fixture and external-inference interface
6. a check that the external **test** split is refused

The run ends with `SMOKE PASS` and exit code 0 only if every verification in `SMOKE_SUMMARY.json` is true.

A single run, the main FedOpenID smoke configuration:

```powershell
.venv\Scripts\python.exe scripts\train_federated.py --prepared-dev data_manifests\ciciot2023_dev_cache --manifest data_manifests\ciciot2023_file_pilot\manifest.csv --subsample-per-role-family 250 --development --seed 42 --clients 4 --rounds 2 --steps 5 --hidden 32 --rho 0.05 --scenario noniid_drift --class-balance --score-mode prototype --ablation full --out runs\manual\fedopenid_full_prototype
```

Variants (identical data, assignment, initialisation and budget; only the stated option changes):
- `--ablation {no-quality,no-consistency,no-shift,sample-count,fedavg}`
- `--score-mode softmax`
- `--reference central` / `--reference local` (softmax)
- `--known-only` (unknown families removed before assignment; open-set metrics are NaN)

Centralized baselines on exactly the rows and clients of a federated run:

```powershell
.venv\Scripts\python.exe scripts\run_baseline.py --model sklearn_mlp --epochs 10 --prepared-dev data_manifests\ciciot2023_dev_cache --manifest data_manifests\ciciot2023_file_pilot\manifest.csv --assignment-from runs\manual\fedopenid_full_prototype --development --seed 42 --rho 0.05 --out runs\manual\central_mlp_64_32
.venv\Scripts\python.exe scripts\run_baseline.py --model hgb_tree --max-iter 100 ... (same arguments) --out runs\manual\tree_hgb
```

Recompute metrics independently from any run's `predictions.csv`:

```powershell
.venv\Scripts\python.exe scripts\recompute_metrics.py --help
```

## 5. Historical equivalence (proves the engine reproduces the original scripts)

```powershell
.venv\Scripts\python.exe scripts\build_legacy_tree.py --out C:\temp\fedopenid_legacy_tree     # must be a new, empty directory
.venv\Scripts\python.exe scripts\legacy_equivalence.py --legacy-tree C:\temp\fedopenid_legacy_tree --out runs\legacy_equivalence_check
```

Expected result: `ALL EQUIVALENT` for 15 cases (about 1.5 minutes). The historical profiles are reached with `--legacy-profile {main,stress,diagnostics,scarcity,deep_gate}`. To reproduce historical stress or diagnostics numbers, add `--participation-mode legacy_post_training`, which keeps the historical defect C-12. New experiments should use the default `pre_training`.

## 6. CICIoMT2024 (external dataset): remaining manual step

1. A human opens http://cicresearch.ca/IOTDataset/CICIoMT2024/ (linked from https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) and completes the CIC registration form.
2. Download **only** the CSV files of `WiFI_and_MQTT/attacks/CSV/train/` and `.../test/`, without PCAP files. Place them unmodified at `data/external/CICIoMT2024/train/` and `data/external/CICIoMT2024/test/`.
3. Inventory, checksums, row counts and the header check. This does no scoring and is safe on the test split:

   ```powershell
   .venv\Scripts\python.exe -I scripts\inventory_ciciomt2024.py --iomt-root data\external\CICIoMT2024 --out runs\dataset_audit\ciciomt2024
   ```

4. Before any scoring, review and freeze the label rules and feature harmonisation:
   - `configs/label_mapping.json`: the CICIoMT2024 rules are PROVISIONAL.
   - `configs/feature_harmonization.csv`: semantic equivalence is UNVERIFIED.
   - Change the `transfer_candidate` schema status from PROPOSED and train a model on that schema.
5. **Only after authorisation** run the train split (development transfer) and finally the reserved test split:

   ```powershell
   .venv\Scripts\python.exe -I scripts\external_inference.py --bundle <frozen CICIoT2023 run> --iomt-root data\external\CICIoMT2024 --split train --out runs\external\train
   .venv\Scripts\python.exe -I scripts\external_inference.py --bundle <frozen run> --iomt-root data\external\CICIoMT2024 --split test --authorize-final-independent-test --out runs\external\final_test
   ```

   The script never trains, recalibrates or selects anything. It assigns clients with a label-independent hash and reports domain shift on trained families separately from novel-family recognition (Spoofing, MQTT).

## 7. Determinism

All randomness derives from `--seed`:
- training: `seed`
- evaluation: `seed + 1000003`
- scenario: `seed + 27183`
- arrival/dropout: `seed + 31337`

The same seed gives bit-identical arrays and predictions, which the smoke run checks. BLAS thread counts can change results at about 1e-16 when batch sizes differ, so compare across machines with tolerance.
