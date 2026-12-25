"""Explicit separation of implemented versus proposed-only manuscript components."""

IMPLEMENTED = {
    "verified_label_buffer": "simulation.py: bounded KeepRecent buffer with --delay-rounds",
    "recency_weighting": "model.fit: exp(-(lambda_base + lambda_shift*I)*age) sampling",
    "local_quantile_calibration": "scoring.calibrate_threshold: u_(ceil((1-rho)M))",
    "moment_shift_alarm": "drift.moment_shift_score (full covariance) and fixed 95% baseline quantile",
    "validation_quality": "simulation: EMA of macro-F1 over supported classes (beta_r=0.2, r_-1=1)",
    "directional_consistency": "aggregation.consistency (q_min=0.1)",
    "adaptive_weights": "aggregation.aggregation_weights (xi, exponent)",
    "clipped_aggregation": "aggregation.clip (R=1)",
    "prototype_score": "scoring prototype statistics (extension, not section-4 base)",
    "class_balanced_sampling": "model.fit class_balance (extension)",
    "unknown_queue_and_rejection_alarm": "simulation (logged only; not evaluated)",
}

PROPOSED_NOT_IMPLEMENTED = {
    "diagonal_shift_monitor": "Section 4 lightweight variant d^diag; not implemented, not evaluated",
    "effective_sample_size_weighting": "n_eff substitution for n_k; not implemented",
    "review_priority": "P^review scheduling; not implemented",
    "minimum_quorum_skip": "J_t < J_min skip rule; implemented only as the empty-arrival skip (J_min = 1)",
    "stale_version_rejection": "message version checks; single-process simulation has no versions",
    "secure_aggregation_or_dp": "not implemented; no privacy guarantee",
}
