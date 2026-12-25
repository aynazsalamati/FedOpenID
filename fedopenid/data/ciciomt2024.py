"""CICIoMT2024 WiFi_and_MQTT CSV adapter (independent external evaluation only).

Labels come exclusively from file names via label_mapping.json rules; the official train/test folder
must agree with the file-name split.  Feature columns are mapped to the CICIoT2023 schema only through
explicit aliases declared in configs/feature_harmonization.csv; a missing or undeclared column is an
error (never zero-filled).  Nothing here fits a transformation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..hashing import sha256_file
from ..schema import CONFIG_DIR, LabelMapping, SchemaError


def column_aliases(path: Path | None = None) -> dict:
    h = pd.read_csv(path or CONFIG_DIR / "feature_harmonization.csv")
    return {r.feature: r.ciciomt2024_column for r in h.itertuples() if isinstance(r.ciciomt2024_column, str) and r.ciciomt2024_column}


def scan(root, mapping: LabelMapping, with_hash=True) -> pd.DataFrame:
    root = Path(root)
    files = sorted(root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {root}")
    rows = []
    for f in files:
        fine, family, split = mapping.iomt_label(f.name)
        folder = f.parent.name.lower()
        if folder in ("train", "test") and folder != split:
            raise ValueError(f"{f}: file-name split {split} disagrees with folder {folder}")
        rows.append(dict(path=f.relative_to(root).as_posix(), file=f.name, split=split, fine=fine, family=family,
                         bytes=f.stat().st_size, sha256=sha256_file(f) if with_hash else None))
    return pd.DataFrame(rows)


def load_split(root, split, features, mapping: LabelMapping, aliases: dict | None = None, inventory=None) -> pd.DataFrame:
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    root = Path(root)
    aliases = aliases if aliases is not None else column_aliases()
    inv = inventory if inventory is not None else scan(root, mapping, with_hash=False)
    parts = []
    for r in inv[inv["split"].eq(split)].itertuples():
        path = root / r.path
        header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
        cols = {}
        for f in features:
            src = aliases.get(f)
            if src is None:
                raise SchemaError(f"No declared CICIoMT2024 column for feature {f!r}")
            if src not in header:
                raise SchemaError(f"{r.file}: declared column {src!r} for {f!r} is missing")
            cols[src] = f
        df = pd.read_csv(path, usecols=list(cols))
        df.columns = [cols[c.strip()] for c in df.columns]
        df = df[list(features)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        df["_source"] = r.path; df["_row"] = np.arange(len(df)); df["_fine"] = r.fine; df["_family"] = r.family; df["_split"] = split
        parts.append(df)
    if not parts:
        raise ValueError(f"No {split} files")
    return pd.concat(parts, ignore_index=True)
