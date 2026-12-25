# Matched weighting experiment

The development comparison uses a fixed CICIoT2023 file split, four simulated clients, eight rounds, 15 local steps, prototype scoring, and seeds 42 through 51. The three variants are full adaptive weighting, adaptive weighting without directional consistency, and sample-count weighting. Clipping, recency sampling, and calibration stay fixed. Unknown evaluation uses BruteForce only. Run the existing development ablation driver with --weighting-only, --scenario noniid_drift, and the ten listed seeds. The per-round output includes the applied aggregation weight and its sample-count counterpart.

The results describe a single development partition, not independent captures. Earlier figures with superseded run configurations are retained as source assets and omitted from the compiled preview.
