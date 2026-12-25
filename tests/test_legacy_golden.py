"""Golden test: the consolidated engine reproduces a historical run bit-for-bit from the verified cache."""
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import PROJECT

HIST = PROJECT.parent / "FedOpenID_complete/development_results_v3/weighting_balanced_sampling"


@pytest.mark.parametrize("variant", ["full", "sample-count", "no-consistency"])
def test_reproduces_historical_seed_42(tmp_path, variant):
    ref = HIST / f"seed_42_{variant}"
    if not ref.exists():
        pytest.skip("historical results not available")
    out = tmp_path / variant
    r = subprocess.run([sys.executable, str(PROJECT / "scripts/train_federated.py"), "--manifest", str(PROJECT / "data_manifests/ciciot2023_file_pilot/manifest.csv"),
                        "--prepared-dev", str(PROJECT / "data_manifests/ciciot2023_dev_cache"), "--out", str(out), "--development",
                        "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--rounds", "8", "--steps", "15",
                        "--seed", "42", "--ablation", variant], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    a, b = np.load(out / "model.npz"), np.load(ref / "model.npz")
    for k in b.files:
        assert np.array_equal(a[k], b[k]), k
    ma, mb = json.loads((out / "metrics.json").read_text()), json.loads((ref / "metrics.json").read_text())
    for k in ("known_accuracy", "known_rejection_rate", "unknown_recall", "unknown_auroc", "known_macro_f1_before_rejection", "benign_alert_rate"):
        assert ma[k] == mb[k], k
