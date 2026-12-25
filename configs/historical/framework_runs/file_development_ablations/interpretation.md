# Exploratory development ablations

These results use file_pilot, a fixed source-file grouping, with BruteForce as the development unknown; the previously examined test families are not loaded. Seeds 42, 43 and 44 vary simulated client assignments, order and initialization, not the source-file split. Known validation observations are reused for client quality. The prototype variant uses centrally fitted preprocessing and a single-process simulation. This is not a final publication experiment.

| Variant | Known accuracy mean | Known rejection mean | Unknown recall mean | Unknown AUROC mean |
|---|---:|---:|---:|---:|
| Full | 0.6410 | 0.0561 | 0.3610 | 0.6299 |
| No directional consistency | 0.6410 | 0.0561 | 0.3610 | 0.6299 |
| No validation quality | 0.6408 | 0.0561 | 0.3610 | 0.6298 |
| No shift-triggered forgetting increment | 0.6413 | 0.0564 | 0.3613 | 0.6312 |
| FedAvg-style compound baseline | 0.6456 | 0.0540 | 0.3617 | 0.6312 |

Differences are negligible for this setup and do not demonstrate an advantage of adaptive components. Clients are randomly balanced within each family and role, so the experiment does not exercise strong client heterogeneity. Full-model aggregation weights ranged from 0.2448 to 0.2628 over all three seeds, near 0.25; the maximum local update norm was 0.2103 against the clipping radius of 1. These observations motivate testing prespecified non-IID and non-stationary scenarios, not post-hoc tuning using final-test labels. Shift alarm rates were approximately 9–31% and do not establish a calibrated false-alarm rate, because the baseline uses only three windows.

FedAvg differs in weighting, clipping, and recency simultaneously. No-shift disables only the shift-triggered increment, leaving base recency weighting. For the individual runs and sample standard deviations, see summary.csv, per_seed.csv, and paired_differences.csv in the same folder.
