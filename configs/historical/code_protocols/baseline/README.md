# CICIoT2023 open-set baseline — phase 1

This project trains a local MLP, not FedAvg or the complete FedOpenID.
No real dataset or experimental performance claims are included.

## Setup
Python 3.10+ recommended.
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt

Obtain the CSV feature files from the official dataset page:
https://www.unb.ca/cic/datasets/iotdataset-2023.html
Extract CSVs under data/ciciot2023/. Do not put generated result CSVs there.

## Run
python train_baseline.py --data data/ciciot2023 --out runs/baseline --label-column label --split file

The default file-level split is approximately 60/15/10/15 percent of files for train/validation/calibration/test. A random file split is NOT a temporal split and cannot guarantee independent capture sessions. Inspect file provenance before publication. The script fails if class coverage is incomplete; do not silently switch protocol to improve scores.

For a smaller, preliminary smoke test only:
python train_baseline.py --data data/ciciot2023 --out runs/row_smoke --split row --max-per-label 1000 --epochs 10

Row splitting is explicitly weaker and can leak correlated sessions. The cap is global per original fine-grained label, not per CSV. Every CSV is scanned in chunks. Memory is bounded approximately by cap times label count plus a chunk. Duplicate feature+fine-label hashes are collapsed before partitioning. Hashing is not proof of session independence, and conflicting labels on identical features need separate auditing.

## Label and feature safeguards
Original named fine labels are expected. Binary labels 0/1 fail loudly. Some redistributed datasets use Label for fine labels and label for binary labels: set --label-column explicitly. Unknown-family mapping is intentionally strict; inspect and extend family() for a reviewed naming variant.
The default whitelist uses original traffic-feature names; unmatched names are not auto-selected. To adapt a different CSV schema, provide --features-file features.json containing an explicitly reviewed JSON list. Never include alternative label/category columns, source identifiers, or timestamps as input features. This code does not support Parquet directly.

Unknown families default to Web BruteForce Spoofing. They never enter train, validation or calibration. File-split unknown examples outside test are marked unused_unknown. Classification uses eight broad families (including benign), not the original 34 labels; per-fine-label sampling changes the evaluation class prior. This is a balanced pilot, not natural deployment prevalence.

## Model and selection
MLP(64,32), train-only median imputation and standardization. Validation macro-F1 selects the epoch. Separate known-only calibration sets the empirical order-statistic rejection threshold. Test is evaluated once after selection. No probability-temperature calibration is performed. Unknown does not mean a confirmed attack.

## Outputs
manifest.csv: original CSV, zero-based row index, hash, labels and subset.
class_counts.csv: sample counts, including unused unknown rows.
history.csv: validation history.
metrics.json: known/unknown metrics and threshold.
classification_report.csv, confusion_matrix.csv, test_predictions.csv.
baseline.joblib: model and preprocessing; only load trusted joblib files.
config.json: command parameters. Also record installed package versions with pip freeze.

No network downloads occur in the code. No federation, drift adaptation, OSCR, DP or secure aggregation is implemented yet. Real-data correctness and label/source grouping must be audited before research claims.
