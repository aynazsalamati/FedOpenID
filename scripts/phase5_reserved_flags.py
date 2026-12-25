"""Per-row overlap flags for reserved test rows (descriptive sensitivity only; no row is removed from any analysis).
vector_in_dev_file: the row's exact 37-feature vector occurs in any file used by a development role (incl. seen hold-out).
dup_sampled_dev_row: it duplicates a row actually sampled into a development role."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; A = PROJECT / "runs/phase2/overlap_audit"; P = "CSV\\CSV\\"
z = np.load(A / "arrays.npz"); h, fidx, pos = z["h"], z["fidx"], z["pos"]; files = pd.read_csv(A / "files.csv")
fmap = dict(zip(P + files.path.str.replace("/", "\\"), files.file))
m = pd.read_csv(PROJECT / "data_manifests/ciciot2023_grouped_confirm/manifest.csv")
seen = pd.read_csv(PROJECT / "data_manifests/ciciot2023_grouped_dev_seen/seen_holdout.csv.gz", usecols=["_source", "_row"])
o = np.lexsort((pos, fidx)); key = fidx[o].astype(np.int64) * (1 << 31) + pos[o]; ho = h[o]
vec = lambda d: ho[np.searchsorted(key, d._source.map(fmap).to_numpy(np.int64) * (1 << 31) + d._row.to_numpy(np.int64))]
t = m[m._split == "test"][["_source", "_row", "_fine"]].copy(); dev = pd.concat([m[m._split != "test"][["_source", "_row"]], seen])
tv = vec(t); devfiles = set(dev._source.map(fmap))
t["vector_in_dev_file"] = np.isin(tv, np.unique(h[np.isin(fidx, list(devfiles))])); t["dup_sampled_dev_row"] = np.isin(tv, vec(dev))
t.to_csv(PROJECT / "data_manifests/ciciot2023_grouped_confirm/reserved_row_flags.csv", index=False)
print(t.groupby("_fine")[["vector_in_dev_file", "dup_sampled_dev_row"]].sum())
sys.exit(0)
