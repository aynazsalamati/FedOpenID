"""Leakage/duplicate audit of a manifest's sampled rows (data validation only; no model is scored)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.data.ciciot2023 import ROLES, load_manifest_rows, load_verified_cache, verify_cache_against_raw  # noqa: E402
from fedopenid.hashing import feature_hash, sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache"); ap.add_argument("--source-sha256"); ap.add_argument("--out", required=True); a = ap.parse_args()
    schema = FeatureSchema.load(); mapping = LabelMapping.load(); F = list(schema.features)
    src = json.loads(Path(a.source_sha256).read_text()) if a.source_sha256 else None
    raw = load_manifest_rows(a.data, a.manifest, schema, mapping, roles=ROLES, verify_hash=True, source_sha256=src)
    out = dict(manifest=str(a.manifest), manifest_sha256=sha256_file(a.manifest), rows=len(raw), all_row_hashes_verified=bool(raw["_hash_verified"].all()),
               source_files_hash_pinned=src is not None)
    if a.cache:
        cache = load_verified_cache(a.cache, a.manifest, schema, mapping)
        dev = raw[raw["_split"].isin(["train", "val", "cal", "dev_unknown"])]
        out["cache_vs_raw"] = verify_cache_against_raw(cache, dev, F)
    raw["fh"] = feature_hash(raw, F)
    out["role_counts"] = raw.groupby(["_split", "_family"]).size().unstack(fill_value=0).to_dict()
    g = raw.groupby("fh")
    sizes = g.size()
    out["feature_only_duplicates"] = dict(groups=int((sizes > 1).sum()), rows_in_groups=int(sizes[sizes > 1].sum()))
    fams = g["_family"].nunique(); out["contradictory_identical_inputs"] = dict(groups=int((fams > 1).sum()), rows=int(sizes[fams > 1].sum()))
    pairs = raw[raw["fh"].isin(fams[fams > 1].index)].groupby("fh")["_family"].apply(lambda s: "|".join(sorted(set(s)))).value_counts().to_dict()
    out["contradictory_family_pairs"] = pairs
    roles = g["_split"].nunique(); cross = raw[raw["fh"].isin(roles[roles > 1].index)]
    out["cross_role_identical_inputs"] = dict(groups=int((roles > 1).sum()), rows=int(len(cross)),
                                              by_role_pair=cross.groupby("fh")["_split"].apply(lambda s: "|".join(sorted(set(s)))).value_counts().to_dict())
    tr = set(raw.loc[raw["_split"].eq("train"), "fh"])
    for role in ("val", "cal", "dev_unknown", "test"):
        r = raw[raw["_split"].eq(role)]
        out[f"{role}_rows_with_identical_input_in_train"] = int(r["fh"].isin(tr).sum())
        if role in ("dev_unknown", "test"):
            u = r[~r["_family"].isin(mapping.known)]
            out[f"{role}_unknown_rows_with_identical_input_in_train"] = int(u["fh"].isin(tr).sum())
    files = raw.groupby("_source")["_split"].nunique()
    out["source_files_in_multiple_roles"] = int((files > 1).sum())
    out["shortcut_screen"] = {}
    for f in F:  # single-feature separability of known families (possible capture-specific shortcut)
        known_rows = raw[raw["_family"].isin(mapping.known)]
        grp = known_rows.groupby(f)["_family"].nunique()
        pure = known_rows[known_rows[f].isin(grp[grp == 1].index)]
        out["shortcut_screen"][f] = round(len(pure) / len(known_rows), 4)
    out["shortcut_screen_note"] = ("Fraction of known rows whose exact value of this single feature occurs with only one family. "
                                   "High values for continuous features (e.g. IAT, Rate) can indicate capture-specific shortcuts.")
    out["identifier_columns_in_schema"] = [f for f in F if f.lower() in {"ts", "timestamp", "id", "src_ip", "dst_ip", "device"}]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf8")
    print(json.dumps({k: v for k, v in out.items() if k != "shortcut_screen"}, indent=1, default=str))
    print(sorted(out["shortcut_screen"].items(), key=lambda kv: -kv[1])[:8])


if __name__ == "__main__":
    main()
