"""Centralized reference models on exactly the rows/clients of a federated run.

--assignment-from RUN reuses RUN/client_assignment.csv, so evaluation rows, calibration rows and the
per-client threshold groups are identical to the federated comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.centralized import evaluate, predict_proba, train_hgb_tree, train_sklearn_mlp  # noqa: E402
from fedopenid.data.ciciot2023 import DEV_ROLES, ROLES, load_manifest_rows, load_verified_cache  # noqa: E402
from fedopenid.evaluation import compute_metrics, confusion, per_client, per_family  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.provenance import RunRecord  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["sklearn_mlp", "hgb_tree"], required=True)
    ap.add_argument("--data"); ap.add_argument("--manifest", required=True); ap.add_argument("--prepared-dev")
    ap.add_argument("--source-sha256"); ap.add_argument("--assignment-from", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--rho", type=float, default=.05)
    ap.add_argument("--development", action="store_true"); ap.add_argument("--known-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--threshold-scope", choices=["client", "global"], default="client")
    a = ap.parse_args(argv)
    dest = Path(a.out); rec = RunRecord(dest, f"baseline_{a.model}")
    try:
        if not 0 < a.rho < 1 or a.epochs < 1 or a.max_iter < 1:
            ap.error("invalid rho/epochs/max-iter")
        schema = FeatureSchema.load(); mapping = LabelMapping.load(); F = list(schema.features)
        if a.prepared_dev:
            data = load_verified_cache(a.prepared_dev, a.manifest, schema, mapping)
        else:
            src = json.loads(Path(a.source_sha256).read_text()) if a.source_sha256 else None
            data = load_manifest_rows(a.data, a.manifest, schema, mapping, roles=DEV_ROLES if a.development else ROLES, source_sha256=src)
        assign = pd.read_csv(Path(a.assignment_from) / "client_assignment.csv")
        data = data.merge(assign[["_source", "_row", "_client"]], on=["_source", "_row"], how="inner", validate="one_to_one")
        if len(data) != len(assign):
            raise ValueError("Assignment rows do not match the loaded data")
        fed_cfg = json.loads((Path(a.assignment_from) / "sim_config.json").read_text())
        if fed_cfg["known_only"] != a.known_only or (fed_cfg["evaluation"] == "development") != a.development:
            raise ValueError("Baseline protocol (known-only/development) must match the federated run")
        known = ["Benign"] + sorted(set(data.loc[data["_split"].eq("train"), "_family"]) - {"Benign"})
        if a.known_only:
            data = data[data["_family"].isin(known)].reset_index(drop=True)
        rec.update(seed=a.seed, config=vars(a), data_provenance=dict(manifest_sha256=sha256_file(a.manifest),
                   assignment_sha256=sha256_file(Path(a.assignment_from) / "client_assignment.csv")))
        if a.model == "sklearn_mlp":
            b = train_sklearn_mlp(data, F, known, a.seed, a.epochs)
            b["history"].to_csv(dest / "history.csv", index=False)
        else:
            b = train_hgb_tree(data, F, known, a.seed, a.max_iter)
        eval_roles = ["val", "dev_unknown"] if a.development else ["test"]
        pred, thr = evaluate(b, data, F, known, data["_client"].to_numpy(), a.rho, eval_roles, a.known_only, a.threshold_scope)
        metrics = compute_metrics(pred, known, not a.known_only)
        metrics.update(model=b["kind"], known_classes=known, threshold_scope=a.threshold_scope, execution="centralized (pooled raw data)",
                       note=("HISTORICAL centralized MLP(64,32): not architecture/budget matched to the federated MLP" if a.model == "sklearn_mlp"
                             else "Tree reference: different model class; max_iter=%d is an assumption (not stated in manuscript)" % a.max_iter))
        pred.to_csv(dest / "predictions.csv", index=False)
        per_family(pred, known).to_csv(dest / "per_family_metrics.csv", index=False)
        per_client(pred).to_csv(dest / "per_client_metrics.csv", index=False)
        confusion(pred, known).to_csv(dest / "confusion_matrix.csv")
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        joblib.dump({k: b[k] for k in ("model", "imputer", "scaler")} | {"features": F, "known": known, "thresholds": thr}, dest / "model.joblib")
        (dest / "bundle.json").write_text(json.dumps(dict(kind=b["kind"], features=F, known_classes=known, thresholds=thr, rho=a.rho,
                                                          model_joblib_sha256=sha256_file(dest / "model.joblib")), indent=2), encoding="utf8")
        re = joblib.load(dest / "model.joblib")
        ev = data["_split"].isin(eval_roles).to_numpy()
        same = np.array_equal(predict_proba(re, data[ev], F), np.column_stack([pred[f"prob_{c}"] for c in known]))
        m2 = compute_metrics(pd.read_csv(dest / "predictions.csv"), known, not a.known_only)
        checks = dict(reloaded_model_predictions_identical=bool(same),
                      metrics_recomputed_from_predictions_csv_equal=all((metrics[k] is None and m2[k] is None) if (metrics[k] is None or m2[k] is None) else (metrics[k] == m2[k] if isinstance(metrics[k], str) else abs(metrics[k] - m2[k]) < 1e-12) for k in m2),
                      calibration_rows_known_only=bool(set(data.loc[data["_split"].eq("cal"), "_family"]) <= set(known)))
        (dest / "protocol_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
        rec.update(metrics=metrics, protocol_checks=checks, sample_counts=data.groupby(["_split", "_family"]).size().rename("rows").reset_index().to_dict("records"))
        print(json.dumps({k: metrics[k] for k in ("known_accuracy", "known_macro_f1_before_rejection", "known_rejection_rate", "unknown_recall", "unknown_auroc")}, indent=1))
        if not all(checks.values()):
            raise AssertionError(f"Protocol checks failed: {checks}")
        rec.finish(0); return 0
    except SystemExit as e:
        rec.finish(2, error=str(e)); raise
    except Exception as e:  # noqa: BLE001
        rec.finish(1, error="".join(traceback.format_exception(e))); raise


if __name__ == "__main__":
    sys.exit(main())
