# FedOpenID

FedOpenID is a simulated federated open-set intrusion-detection study for IoT traffic. Models are trained on **CICIoT2023**, using a capture-grouped split, and evaluated externally on **CICIoMT2024**. It compares two adaptive client-weighting rules, V1 and the robustified V2, against sample-count, clipping-only, FedAvg, geometric-median and pooled (Central) references. It also evaluates two kNN novelty detectors, F (federated hidden embedding) and R (raw features).

Status: Phases V (in-domain confirmation) and VI (external evaluation) are complete and independently verified. Phases VII and VIII audited them. The manuscript is being rewritten.

**Scope and limitations.**
- Federated learning is simulated in one process, and preprocessing is fitted on pooled client rows.
- The study makes **no privacy, secure-aggregation or general Byzantine-robustness claim**.
- Absolute cross-dataset performance is weak.
- The analysis plans were pre-specified and hash-frozen in version control; they were not publicly preregistered.

## Results at a glance

20 paired seeds; Holm correction within each family; one-sided tests.

| | Hypothesis | Estimate [95% CI] | Outcome |
|---|---|---|---|
| H1 | V2 non-inferior to V1, clean, CICIoT2023 | −0.022 [−0.055, 0.011] | not supported |
| H2 | V2 > V1 under attack, CICIoT2023 | +0.278 [0.235, 0.321] | supported |
| H3 | V2 > clipping-only under attack, CICIoT2023 | +0.153 [0.114, 0.192] | supported |
| H4 | F flags > 50% of reserved unseen captures | 0.465 [0.425, 0.505] | not supported |
| H5 | False-novel rate on seen families < 0.10 | 0.049 [0.047, 0.050] | supported |
| X1 | V2 non-inferior to V1, clean, CICIoMT2024 | +0.0085 [0.006, 0.011] | supported |
| X2 | V2 > V1 under attack, CICIoMT2024 | +0.086 [0.054, 0.119] | supported |
| X3 | V2 > clipping-only under attack, CICIoMT2024 | +0.031 [0.007, 0.054] | supported |
| X4 | F flags > 50% of MQTT (novel) | 0.340 [0.238, 0.441] | not supported |
| X5 | Known-family false-novel rate < 0.10, CICIoMT2024 | 0.095 [0.068, 0.121] | not supported |

An exploratory finding: the unweighted geometric median (RA_geomedian) is at least as robust as V2 under attack.

## Documentation

- [Reproduction guide](REPRODUCE.md)
- [Dataset and cache restoration](DATA_RESTORE.md)
- [Version history](VERSIONS.md)
- [Experiment configurations](configs/)

## Layout

| Folder | Content |
|---|---|
| `fedopenid/` | Engine: simulation, aggregation, scoring, preprocessing |
| `baselines/` | Centralised references |
| `scripts/` | Runners (`phase4_confirmation.py`, `phase6_external.py`), verifiers, analyses, figures |
| `configs/` | Schemas, harmonization, label mapping, frozen plans and approvals |
| `data_manifests/` | Manifests, source SHA-256 lists, cache metadata. Dataset rows are excluded from the public repository. |
| `tests/` | pytest suite |
| `historical_code/` | Read-only original code, used for legacy-equivalence tests |

## Quick start (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1    # Python 3.11, locked requirements
.venv\Scripts\python.exe -m pytest -q                       # some tests require restored data or run artifacts
```

Then restore the data (`DATA_RESTORE.md`) and follow `REPRODUCE.md`.
