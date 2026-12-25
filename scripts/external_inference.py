"""Zero-shot external inference of a FROZEN CICIoT2023 FedOpenID bundle on CICIoMT2024.

Loads the exact frozen model, schema, preprocessing statistics, prototypes, thresholds and config.
It never trains, fine-tunes, recalibrates or selects anything with CICIoMT2024.  Domain shift on
trained families and novel-family recognition are reported separately.

Scoring the reserved CICIoMT2024 *test* split requires --authorize-final-independent-test, which must
only be passed after the protocol has been approved.  Target-domain adaptation or recalibration must be
a separately named experiment and is not implemented here.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.allocation import label_independent_assignment  # noqa: E402
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.data.ciciomt2024 import column_aliases, load_split, scan  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.provenance import RunRecord  # noqa: E402
from fedopenid.schema import LabelMapping  # noqa: E402


def external_metrics(pred, bundle_known, protocol):
    known_ext = [c for c in protocol["known_trained"] if c in bundle_known]
    novel = protocol["external_unknown_candidates"]
    fam = pred["_family"].to_numpy()
    k = np.isin(fam, known_ext); u = np.isin(fam, novel)
    other = ~(k | u)
    if other.any():
        raise ValueError(f"External families outside the recorded protocol: {sorted(set(fam[other]))}")
    rej = pred["rejected"].to_numpy(bool); s = pred["score"].to_numpy(float); pk = pred["predicted_known"].to_numpy()
    shift = dict(families=known_ext, n=int(k.sum()),
                 accuracy_before_rejection=float((pk[k] == fam[k]).mean()) if k.any() else None,
                 macro_f1_present_trained_families=float(f1_score(fam[k], pk[k], labels=known_ext, average="macro", zero_division=0)) if k.any() else None,
                 rejection_rate=float(rej[k].mean()) if k.any() else None,
                 benign_alert_rate=float(((pk[fam == "Benign"] != "Benign") | rej[fam == "Benign"]).mean()) if (fam == "Benign").any() else None,
                 per_family={f: dict(n=int((fam == f).sum()), accuracy=float((pk[fam == f] == f).mean()), rejection=float(rej[fam == f].mean()))
                             for f in known_ext if (fam == f).any()},
                 trained_without_external_support=[c for c in protocol["known_trained_without_external_support"]])
    novelty = dict(families=novel, n=int(u.sum()),
                   recall=float(rej[u].mean()) if u.any() else None,
                   auroc_vs_external_known=float(roc_auc_score(u[k | u], s[k | u])) if (u.any() and k.any()) else None,
                   accepted_as_benign=float(((pk[u] == "Benign") & ~rej[u]).mean()) if u.any() else None,
                   per_family={f: dict(n=int((fam == f).sum()), recall=float(rej[fam == f].mean())) for f in novel if (fam == f).any()})
    return dict(domain_shift_on_trained_families=shift, novel_family_recognition=novelty,
                note="Thresholds were calibrated on CICIoT2023 only; rejection of shifted known traffic and of novel families are confounded and reported separately.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="Frozen CICIoT2023 run directory (bundle.json + model.npz)")
    ap.add_argument("--iomt-root", required=True); ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--client-seed", type=int, default=20240101)
    ap.add_argument("--authorize-final-independent-test", action="store_true")
    ap.add_argument("--allow-provisional-schema", action="store_true", help="Interface testing only (synthetic fixtures)")
    ap.add_argument("--harmonization", default=None)
    a = ap.parse_args(argv)
    if a.split == "test" and not a.authorize_final_independent_test:
        ap.error("The CICIoMT2024 test split is the reserved independent test. Not authorised in this phase.")
    dest = Path(a.out); rec = RunRecord(dest, "external_inference")
    try:
        mapping = LabelMapping.load()
        protocol = mapping.raw["ciciomt2024"]["external_protocol"]
        before = sha256_file(Path(a.bundle) / "model.npz")
        b = Bundle(a.bundle)
        meta = b.meta
        if not a.allow_provisional_schema and not str(meta.get("schema_id", "")).startswith("ciciot2023_to_ciciomt2024") :
            raise ValueError("Bundle was not trained with the frozen transfer schema; retrain on CICIoT2023 with it first")
        inv = scan(a.iomt_root, mapping, with_hash=True)
        inv.to_csv(dest / "external_inventory.csv", index=False)
        data = load_split(a.iomt_root, a.split, meta["features"], mapping, column_aliases(Path(a.harmonization) if a.harmonization else None), inv)
        keys = (data["_source"] + ":" + data["_row"].astype(str)).tolist()
        client = label_independent_assignment(keys, meta["n_clients"], a.client_seed)
        out = b.predict(data[meta["features"]], client)
        pred = pd.concat([data[["_source", "_row", "_fine", "_family", "_split"]], out], axis=1)
        pred["_client"] = client
        pred.to_csv(dest / "external_predictions.csv", index=False)
        metrics = external_metrics(pred, b.known, protocol)
        metrics.update(split=a.split, n_rows=int(len(pred)), bundle=str(Path(a.bundle).resolve()), bundle_model_sha256=before,
                       bundle_schema=meta["schema_id"], client_assignment=f"blake2b(client_seed:source:row) mod {meta['n_clients']} (label independent)",
                       recalibrated=False, fitted_on_external=False)
        after = sha256_file(Path(a.bundle) / "model.npz")
        if after != before:
            raise AssertionError("Frozen bundle changed during external inference")
        (dest / "external_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        rec.update(metrics=metrics, inventory_rows=len(inv)); rec.finish(0)
        print(json.dumps(metrics, indent=1)[:2000]); return 0
    except Exception as e:  # noqa: BLE001
        rec.finish(1, error="".join(traceback.format_exception(e))); raise


if __name__ == "__main__":
    sys.exit(main())
