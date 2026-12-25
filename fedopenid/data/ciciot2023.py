"""CICIoT2023 adapter for the folder-labelled per-pcap CSV collection.

Rows are only ever loaded through a manifest.  Every loaded row is re-hashed with the historical
algorithm and compared to the manifest ``_hash``; folder labels are re-derived and compared with the
manifest ``_fine``/``_family``.  Any mismatch is an error (never a silent substitution).

Numerical note: the historical manifest hashes were produced with the pandas 2.x C parser.  pandas>=3
parses ~3% of the computed columns 1 ULP differently, which breaks verification; the project therefore
pins pandas 2.3.x (see requirements.txt and AUDIT_REPORT.md).
"""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from ..hashing import historical_row_hash, sha256_file
from ..schema import FeatureSchema, LabelMapping, SchemaError

CHUNK = 100_000  # must equal the historical read_csv chunksize for dtype-identical hashing
ROLES = ("train", "val", "cal", "dev_unknown", "test")
DEV_ROLES = ("train", "val", "cal", "dev_unknown")


class ManifestError(ValueError):
    pass


def resolve_source(root: Path, source: str, strip_prefix=("CSV", "CSV")) -> Path:
    parts = list(PureWindowsPath(source.replace("/", "\\")).parts)
    candidates = [root.joinpath(*parts)]
    if tuple(parts[: len(strip_prefix)]) == tuple(strip_prefix):
        candidates.append(root.joinpath(*parts[len(strip_prefix):]))
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Manifest source {source!r} not found under {root}")


def validate_manifest(m: pd.DataFrame, mapping: LabelMapping, roles=ROLES) -> pd.DataFrame:
    required = {"_source", "_row", "_hash", "_fine", "_family", "_split"}
    if not required.issubset(m.columns):
        raise ManifestError(f"Manifest missing columns {sorted(required - set(m.columns))}")
    if m.duplicated(["_source", "_row"]).any():
        raise ManifestError("Duplicate (_source, _row) entries in manifest")
    bad_roles = set(m["_split"]) - set(ROLES) - {"unused_unknown"}
    if bad_roles:
        raise ManifestError(f"Unexpected roles {bad_roles}")
    if m.groupby("_source")["_split"].nunique().max() > 1:
        raise ManifestError("A source file is assigned to more than one role")
    fam = m["_fine"].map(mapping.ciciot_family)
    if not fam.eq(m["_family"]).all():
        raise ManifestError("Manifest _family disagrees with label_mapping.json")
    folder = m["_source"].map(lambda s: PureWindowsPath(s.replace("/", "\\")).parent.name)
    if not folder.eq(m["_fine"]).all():
        raise ManifestError("Manifest _fine disagrees with the source folder label")
    unknown_fams = set(mapping.development_unknown + mapping.internal_unknown)
    for role in ("train", "val", "cal"):
        leak = set(m.loc[m["_split"].eq(role), "_family"]) & unknown_fams
        if leak:
            raise ManifestError(f"Unknown families {leak} present in role {role}")
    if (m["_row"] < 0).any():
        raise ManifestError("Negative row index")
    return m[m["_split"].isin(roles)].copy()


def load_manifest_rows(root, manifest_path, schema: FeatureSchema, mapping: LabelMapping,
                       roles=DEV_ROLES, verify_hash=True, source_sha256: dict | None = None,
                       progress=None) -> pd.DataFrame:
    """Load manifest rows from raw CSVs; re-derive labels and verify row hashes."""
    root = Path(root)
    m = pd.read_csv(manifest_path)
    m = validate_manifest(m, mapping, roles)
    parts = []
    groups = list(m.groupby("_source", sort=True))
    for i, (source, group) in enumerate(groups, 1):
        path = resolve_source(root, source)
        if progress:
            progress(f"[{i}/{len(groups)}] {source}")
        if source_sha256 is not None:
            expected = source_sha256.get(source)
            if expected is None or sha256_file(path) != expected:
                raise ManifestError(f"Source file hash mismatch or unrecorded: {source}")
        header = pd.read_csv(path, nrows=0).columns
        schema.check_header(header, source)
        wanted = group.set_index("_row").sort_index()
        fine = path.parent.name
        family = mapping.ciciot_family(fine)
        offset = 0
        for block in pd.read_csv(path, chunksize=CHUNK):
            block.columns = block.columns.astype(str).str.strip()
            idx = wanted.index[(wanted.index >= offset) & (wanted.index < offset + len(block))]
            if len(idx):
                x = block.iloc[idx.to_numpy() - offset][list(schema.features)]
                x = x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
                meta = wanted.loc[idx].reset_index()
                if verify_hash:
                    h = historical_row_hash(x, pd.Series([fine] * len(x)), pd.Series([family] * len(x)))
                    expected = meta["_hash"].astype("uint64").to_numpy()
                    if not np.array_equal(h, expected):
                        bad = meta.loc[h != expected, "_row"].tolist()[:5]
                        raise ManifestError(f"{source}: {int((h != expected).sum())} row hash mismatches (e.g. rows {bad})")
                parts.append(pd.concat([x, meta], axis=1))
            offset += len(block)
            if len(wanted) and offset > int(wanted.index.max()):
                break
    data = pd.concat(parts, ignore_index=True)
    if len(data) != len(m):
        raise ManifestError(f"{len(m) - len(data)} manifest rows do not exist in the dataset")
    data["_hash_verified"] = bool(verify_hash)
    return data


def load_verified_cache(cache_dir, manifest_path, schema: FeatureSchema, mapping: LabelMapping) -> pd.DataFrame:
    """Load the historical development cache after checking both recorded checksums.

    Replaces the historical check of an absolute Windows data_root (non-portable); the data root
    is recorded for provenance but not required to exist.
    """
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "cache_metadata.json").read_text(encoding="utf8"))
    if sha256_file(manifest_path) != meta["manifest_sha256"]:
        raise ManifestError("Manifest checksum differs from cache metadata")
    if sha256_file(cache_dir / "development.csv.gz") != meta["cache_sha256"]:
        raise ManifestError("Cache checksum differs from cache metadata")
    if tuple(meta["features"]) != tuple(schema.features):
        raise SchemaError("Cache feature list differs from the frozen schema")
    data = pd.read_csv(cache_dir / "development.csv.gz", float_precision="round_trip")
    if len(data) != meta["rows"] or not set(data["_split"]).issubset(DEV_ROLES):
        raise ManifestError("Invalid development cache")
    validate_manifest(data[["_source", "_row", "_hash", "_fine", "_family", "_split"]], mapping, DEV_ROLES)
    lab_mismatch = data["_fine"].map(mapping.ciciot_family).ne(data["_family"])
    if lab_mismatch.any():
        raise ManifestError("Cache label mapping mismatch")
    # the cache rows must be exactly the manifest's development rows
    m = pd.read_csv(manifest_path)
    m = m[m["_split"].isin(DEV_ROLES)]
    a = data.set_index(["_source", "_row"]).sort_index()
    b = m.set_index(["_source", "_row"]).sort_index()
    if not a.index.equals(b.index) or not (a["_split"] == b["_split"]).all():
        raise ManifestError("Cache rows/roles differ from manifest development rows")
    # Row hashes cannot be recomputed from the pooled cache (the historical hash depends on per-chunk
    # read_csv dtypes of the raw file).  Content is verified with verify_cache_against_raw().
    data["_hash_verified"] = False
    return data


def verify_cache_against_raw(cache: pd.DataFrame, raw: pd.DataFrame, features) -> dict:
    """Exact value equality between cached rows and hash-verified raw rows (NaN == NaN)."""
    if not raw["_hash_verified"].all():
        raise ManifestError("Raw rows must be hash-verified first")
    a = cache.set_index(["_source", "_row"]).sort_index()
    b = raw.set_index(["_source", "_row"]).sort_index()
    if not a.index.equals(b.index):
        raise ManifestError("Cache and raw rows differ in identity")
    va = a[list(features)].to_numpy(dtype=float); vb = b[list(features)].to_numpy(dtype=float)
    eq = (va == vb) | (np.isnan(va) & np.isnan(vb))
    labels_equal = bool((a["_fine"] == b["_fine"]).all() and (a["_family"] == b["_family"]).all() and (a["_split"] == b["_split"]).all())
    return dict(rows=int(len(a)), rows_exactly_equal=int(eq.all(axis=1).sum()), cells_differing=int((~eq).sum()),
                labels_and_roles_equal=labels_equal, identical=bool(eq.all() and labels_equal))
