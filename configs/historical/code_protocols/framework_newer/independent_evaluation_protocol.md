# Draft independent evaluation protocol (not yet executed)

Status: frozen candidate evaluation configuration for review; no independent dataset or verified session partition is currently available in the workspace. This document does not certify a completed independent evaluation. The previously examined Web, Spoofing and BruteForce rows and families are not an untouched final test.

## Candidate models and training

Evaluate both the original section-4 model (maximum-softmax scoring and recency-weighted local training) and the exploratory variant (local class-balanced sampling and federated diagonal prototype scoring). Use the existing implementation, noniid_drift simulated-client scenario, four clients, seeds 42, 43, and 44, eight communication rounds, 15 local optimization steps per round, rho 0.05, and otherwise documented default parameters. Fit imputation and standardization using only initial simulated training-period rows; freeze transformations, encoder, prototypes, local calibration thresholds and all configuration before opening final test outcomes. Client assignments, seeds, and source manifests must be recorded. No model, threshold, feature, split, or hyperparameter selection may use the independent test.

## Dataset and separation requirements

Acquire an independently collected, documented dataset with compatible numerical traffic features, known benign and attack labels, and attack families disjoint from the training known-class set. Identify a source-provenance-based split at capture/session/device level where possible. Audit feature names, units, label definitions and capture provenance before model use; absence of compatible features, undocumented units, or inability to map labels reliably is a stop condition, not a reason to silently drop features. Capture groups from model fitting, validation, calibration and final test must not overlap. Specify dataset version, source, license, extraction and cryptographic checksums. This is an external-domain-shift evaluation; differences cannot automatically be attributed to open-set capability alone. A separate known-versus-unknown family mapping and any client mapping must be finalized before scoring.

## Scoring and reports

Report per-seed and per-client known macro F1 before rejection, known accuracy, benign alert rate, known rejection rate, unknown recall, unknown AUROC, confusion matrices and per-unknown-family rejection rates. Report support counts, prevalence, missing classes and uncertainty appropriate to independent capture units when sufficient units exist. Predictions and outputs are generated once after the protocol and dataset mapping are fixed; retain failures and all runs. Compare paired seeds descriptively without claiming statistical significance from three simulated seeds. Record runtime and environment. Do not interpret individual update or prototype sharing as a formal privacy guarantee.

## Why the current workspace cannot satisfy this protocol

Only CICIoT2023 CSVs and an archive of those CSVs are apparent in the workspace. Existing file_pilot derives from the row-level manifest previously evaluated on its supposed test families. Different filenames alone cannot establish independence of capture sessions. Consequently, previously examined datasets cannot be relabeled as a fresh independent final test without supporting provenance and a valid prespecified holdout.
