"""Self-contained, independently executable inference bundle.

model.npz keeps the historical keys (arr_0..arr_{2L+1}, imputer, mean, scale, thresholds, prototypes*)
and adds every local-only model (local_<k>_arr_<i>).  bundle.json records the feature schema, known
classes, threshold rule, score mode, label-mapping hash and the training configuration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hashing import sha256_file
from .model import forward
from .preprocessing import Preprocessor
from .scoring import prototype_distance

BUNDLE_VERSION = "fedopenid-bundle/2"


def save_bundle(dest: Path, res: dict, schema_id: str, extra: dict | None = None):
    dest = Path(dest)
    p = res["params"]; pre = res["preprocessor"]
    arrays = {f"arr_{i}": v for i, v in enumerate(p)}
    arrays.update(imputer=pre.imputer, mean=pre.mean, scale=pre.scale, thresholds=np.asarray(res["thresholds"]))
    if res.get("prototypes") is not None:
        arrays.update(prototypes=res["prototypes"][0], prototype_variance=res["prototypes"][1], prototype_counts=res["prototypes"][2])
    ref = res["config"]["reference"]
    if ref == "local":
        for k, model in enumerate(res["local_models"]):
            for i, v in enumerate(model):
                arrays[f"local_{k}_arr_{i}"] = v
    np.savez(dest / "model.npz", **arrays)
    meta = dict(bundle_version=BUNDLE_VERSION, schema_id=schema_id, features=res["features"], known_classes=res["known"],
                n_param_arrays=len(p), score_mode=res["config"]["score_mode"], execution=ref,
                n_clients=res["config"]["clients"], rho=res["config"]["rho"],
                threshold_rule="tau_k = sorted known-calibration scores at index ceil((1-rho)M)-1; reject if score > tau_k",
                known_only=res["config"]["known_only"], config=res["config"],
                model_npz_sha256=sha256_file(dest / "model.npz"), **(extra or {}))
    (dest / "bundle.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf8")
    return meta


class Bundle:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.meta = json.loads((self.dir / "bundle.json").read_text(encoding="utf8"))
        if self.meta.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError("Unsupported bundle version")
        if sha256_file(self.dir / "model.npz") != self.meta["model_npz_sha256"]:
            raise ValueError("model.npz does not match its recorded checksum")
        z = np.load(self.dir / "model.npz")
        self.params = [z[f"arr_{i}"] for i in range(self.meta["n_param_arrays"])]
        self.pre = Preprocessor(self.meta["features"], z["imputer"], z["mean"], z["scale"])
        self.thresholds = z["thresholds"]
        self.proto = (z["prototypes"], z["prototype_variance"]) if "prototypes" in z.files else None
        self.local = None
        if self.meta["execution"] == "local":
            self.local = [[z[f"local_{k}_arr_{i}"] for i in range(self.meta["n_param_arrays"])] for k in range(self.meta["n_clients"])]
        self.known = self.meta["known_classes"]

    def predict(self, frame: pd.DataFrame, client: np.ndarray, open_set: bool | None = None) -> pd.DataFrame:
        """Score raw feature rows with frozen preprocessing; never fits or recalibrates anything."""
        client = np.asarray(client, dtype=int)
        if len(client) != len(frame) or (client < 0).any() or (client >= self.meta["n_clients"]).any():
            raise ValueError("Invalid client assignment for prediction")
        X = self.pre.transform_numpy(frame)
        prob = forward(self.params, X)[1]
        if self.meta["score_mode"] == "prototype":
            h, _ = forward(self.params, X)
            s = prototype_distance(h, *self.proto)
        else:
            s = 1 - prob.max(axis=1)
        if self.local is not None:
            for k, model in enumerate(self.local):
                mask = client == k
                if mask.any():
                    prob[mask] = forward(model, X[mask])[1]
                    s[mask] = 1 - prob[mask].max(axis=1)
        open_set = (not self.meta["known_only"]) if open_set is None else open_set
        thr = self.thresholds[client]
        rej = (s > thr) if open_set else np.zeros(len(s), dtype=bool)
        out = pd.DataFrame({"score": s, "threshold": thr, "rejected": rej,
                            "predicted_known": [self.known[i] for i in prob.argmax(1)]}, index=frame.index)
        out["final_prediction"] = np.where(rej, "Unknown", out["predicted_known"])
        for j, name in enumerate(self.known):
            out[f"prob_{name}"] = prob[:, j]
        return out
