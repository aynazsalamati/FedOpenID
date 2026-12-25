"""Rescore a saved FedOpenID checkpoint with maximum-softmax scoring (Phase II checkpoint reuse).

The model is NOT retrained: parameters, preprocessing and closed-set predictions come from the saved bundle;
only the unknownness score and the per-client thresholds (recalibrated on the same known calibration rows
with the same order-statistic rule) change.

    python scripts/phase2_rescore.py --run RUN_DIR --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.evaluation import compute_metrics, confusion, per_client, per_family  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.model import forward  # noqa: E402
from fedopenid.scoring import calibrate_threshold  # noqa: E402

CACHE = "data_manifests/ciciot2023_dev_cache"
MANIFEST = "data_manifests/ciciot2023_file_pilot/manifest.csv"


def load_data():
    from fedopenid.data.ciciot2023 import load_verified_cache
    from fedopenid.schema import FeatureSchema, LabelMapping
    return load_verified_cache(CACHE, MANIFEST, FeatureSchema.load(), LabelMapping.load()).set_index(["_source", "_row"])


def rescore(run: Path, out: Path, data_idx: pd.DataFrame) -> dict:
    run, out = Path(run), Path(out); out.mkdir(parents=True, exist_ok=True)
    b = Bundle(run)
    if b.meta["execution"] == "local":
        raise ValueError("local-only runs are already softmax-scored")
    pred = pd.read_csv(run / "predictions.csv"); cal = pd.read_csv(run / "calibration_scores.csv")
    K = b.meta["n_clients"]; rho = b.meta["rho"]; known = b.known

    def probs(frame_keys):
        fr = data_idx.loc[list(zip(frame_keys["_source"], frame_keys["_row"]))].reset_index()
        return forward(b.params, b.pre.transform_numpy(fr))[1]

    cs = 1 - probs(cal).max(axis=1)
    thr = [calibrate_threshold(cs[cal["_client"].to_numpy() == k], rho) for k in range(K)]
    prob = probs(pred)
    # predictions.csv stores probabilities as decimal text, so compare with a round-trip tolerance
    max_prob_diff = float(max(np.abs(prob[:, j] - pred[f"prob_{c}"].to_numpy()).max() for j, c in enumerate(known)))
    if max_prob_diff > 1e-12 or not (np.array(known)[prob.argmax(1)] == pred["predicted_known"].to_numpy()).all():
        raise AssertionError(f"Checkpoint does not reproduce the saved predictions (max prob diff {max_prob_diff})")
    s = 1 - prob.max(axis=1)
    new = pred.copy()
    new["score"] = s; new["threshold"] = np.asarray(thr)[pred["_client"].to_numpy()]
    new["rejected"] = False if b.meta["known_only"] else s > new["threshold"]
    new["final_prediction"] = np.where(new["rejected"], "Unknown", new["predicted_known"])
    open_set = not b.meta["known_only"]
    m = compute_metrics(new, known, open_set)
    m.update(score_mode="softmax", rescored_from=str(run.resolve()), checkpoint_model_npz_sha256=b.meta["model_npz_sha256"],
             known_classes=known, execution=b.meta["execution"], ablation=b.meta["config"]["ablation"], known_only=b.meta["known_only"])
    new.to_csv(out / "predictions.csv", index=False)
    c2 = cal.copy(); c2["score"] = cs; c2["threshold"] = np.asarray(thr)[cal["_client"].to_numpy()]
    c2.to_csv(out / "calibration_scores.csv", index=False)
    per_client(new).to_csv(out / "per_client_metrics.csv", index=False)
    per_family(new, known).to_csv(out / "per_family_metrics.csv", index=False)
    confusion(new, known).to_csv(out / "confusion_matrix.csv")
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf8")
    (out / "rescore_record.json").write_text(json.dumps(dict(source_run=str(run.resolve()), model_npz_sha256=sha256_file(run / "model.npz"),
                                                             thresholds=thr, max_abs_prob_diff_vs_saved_csv=max_prob_diff, rule="tau_k = ceil((1-rho)M)-th order statistic of known calibration softmax scores"), indent=2), encoding="utf8")
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rescore(Path(a.run), Path(a.out), load_data())


if __name__ == "__main__":
    main()
