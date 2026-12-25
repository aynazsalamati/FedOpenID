"""File hashes, historical manifest row hashes and feature-only hashes."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def historical_row_hash(x_features: pd.DataFrame, fine: pd.Series, family: pd.Series) -> np.ndarray:
    """Exact re-implementation of the hash written by the historical train_baseline.py.

    The historical code hashed ``x = block[features].apply(to_numeric).replace(inf, nan)`` with the
    fine label and family appended as the last two columns, using ``pd.util.hash_pandas_object
    (x, index=False)``.  Dtypes are those inferred by ``read_csv`` for each 100,000-row chunk, so the
    caller must reproduce that chunking.
    """
    x = x_features.copy()
    x["_fine"] = fine.astype(str).str.strip().to_numpy(dtype=object)
    x["_family"] = family.to_numpy(dtype=object)
    x["_fine"] = x["_fine"].astype(object)
    x["_family"] = x["_family"].astype(object)
    return pd.util.hash_pandas_object(x, index=False).astype("uint64").to_numpy()


def feature_hash(frame: pd.DataFrame, features) -> np.ndarray:
    """Dtype-independent feature-only hash (float64 canonicalisation, NaN-aware)."""
    values = frame[list(features)].to_numpy(dtype=np.float64)
    values = np.where(np.isnan(values), np.nan, values) + 0.0  # normalise -0.0
    return pd.util.hash_pandas_object(pd.DataFrame(values), index=False).astype("uint64").to_numpy()


def feature_label_hash(frame: pd.DataFrame, features, label_col: str) -> np.ndarray:
    fh = feature_hash(frame, features)
    lab = pd.util.hash_pandas_object(frame[label_col].astype(str).astype(object), index=False).to_numpy()
    return pd.util.hash_pandas_object(pd.DataFrame({"f": fh, "l": lab}), index=False).astype("uint64").to_numpy()
