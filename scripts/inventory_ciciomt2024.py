"""Inventory a downloaded CICIoMT2024 WiFi_and_MQTT CSV release WITHOUT scoring it.

Records, per file: relative path, split (file name and folder must agree), fine label,
family (configs/label_mapping.json rules), bytes, SHA-256, row count, header SHA-256 and
whether every column required by the declared feature aliases is present.
No model is loaded, nothing is fitted, and no feature values are summarised, so running
this on the test split does not consume the reserved independent test.

    .venv\\Scripts\\python.exe -I scripts/inventory_ciciomt2024.py --iomt-root data/external/CICIoMT2024 --out runs/dataset_audit/ciciomt2024
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from fedopenid.data.ciciomt2024 import column_aliases, scan  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iomt-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--schema-variant", default="transfer_candidate", choices=["internal", "transfer_candidate"])
    a = ap.parse_args()
    root, out = Path(a.iomt_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mapping = LabelMapping.load()
    features = FeatureSchema.load(variant=a.schema_variant).features
    aliases = column_aliases()
    needed = [aliases.get(f, f) for f in features]

    inv = scan(root, mapping, with_hash=True)
    n_rows, header_sha, missing = [], [], []
    for rel in inv.path:
        with open(root / rel, "rb") as fh:
            header = fh.readline()
            n = sum(1 for _ in fh)
        cols = [c.strip() for c in header.decode("utf-8-sig").strip().split(",")]
        n_rows.append(n)
        header_sha.append(hashlib.sha256(header).hexdigest())
        missing.append(";".join(c for c in needed if c not in cols))
    inv["rows"] = n_rows
    inv["header_sha256"] = header_sha
    inv["missing_schema_columns"] = missing
    inv.to_csv(out / "ciciomt2024_inventory.csv", index=False)

    summary = dict(
        root=str(root.resolve()), files=int(len(inv)), bytes=int(inv.bytes.sum()), rows=int(inv.rows.sum()),
        rows_by_split_family={f"{s}|{f}": int(n) for (s, f), n in inv.groupby(["split", "family"]).rows.sum().items()},
        distinct_headers=int(inv.header_sha256.nunique()),
        files_missing_schema_columns=int((inv.missing_schema_columns != "").sum()),
        schema_variant=a.schema_variant,
        note="Inventory only: no model loaded, nothing fitted, no values summarised.",
    )
    (out / "ciciomt2024_inventory.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if summary["files_missing_schema_columns"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
