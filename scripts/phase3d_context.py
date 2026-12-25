"""Phase III-D: build the ROW-CONTEXT PROXY features (frozen plan configs/PHASE3D_PLAN.json) with provenance checks.

Only the 56 raw files backing the grouped development cache are opened. Each is sha256-verified against
data_manifests/ciciot2023_source_sha256.json and every cached row must equal raw row _row exactly.
Output: runs/phase3d/context_features.csv.gz (+ context_provenance.json). NOT session/flow features.
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = Path("<RAW_DATA_ROOT>cloud-iot-ids/data/CICIoT2023/raw_csv")
CACHE = PROJECT / "data_manifests/ciciot2023_grouped_dev/development.csv.gz"
K = 8


def one(args):
    src, rows, feats, cached = args
    path = RAW / src.replace("CSV\\CSV\\", "").replace("\\", "/")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    raw = pd.read_csv(path, nrows=int(max(rows)) + 1, usecols=feats, float_precision="round_trip")[feats].to_numpy(float)
    raw = np.where(np.isinf(raw), np.nan, raw)  # as the project loader (fedopenid/data/ciciot2023.py: inf -> NaN)
    # exact equality, or float-parser rounding only (relative difference <= 1e-12; recorded)
    rel = np.abs(raw[rows] - cached) / np.maximum(np.abs(cached), 1e-300)
    eq = (raw[rows] == cached) | (np.isnan(raw[rows]) & np.isnan(cached)) | (rel <= 1e-12)
    maxrel = float(np.nanmax(np.where(raw[rows] == cached, 0, rel))) if len(rows) else 0.
    out = []
    for i in rows:
        w = raw[max(0, i - K):i]
        out.append(np.r_[np.nanmean(w, 0), np.nanstd(w, 0)] if len(w) else np.full(2 * len(feats), np.nan))
    return src, h.hexdigest(), bool(eq.all()), int((~eq.all(1)).sum()), np.array(out), maxrel


def main():
    d = pd.read_csv(CACHE, float_precision="round_trip"); feats = [c for c in d.columns if not c.startswith("_")]
    assert set(d._split) <= {"train", "val", "cal", "dev_unknown"}
    pinned = json.loads((PROJECT / "data_manifests/ciciot2023_source_sha256.json").read_text())
    jobs = [(s, g._row.to_numpy(), feats, g[feats].to_numpy(float)) for s, g in d.groupby("_source")]
    ctx = np.full((len(d), 2 * len(feats)), np.nan); prov = {}
    with ProcessPoolExecutor(8) as ex:
        for src, sha, ok, nbad, arr, maxrel in ex.map(one, jobs):
            idx = d.index[d._source == src]; ctx[idx] = arr
            prov[src] = dict(sha256=sha, sha_matches_pinned=(sha == pinned.get(src)), rows=len(idx), rows_equal=ok, rows_mismatch=nbad, max_relative_diff=maxrel)
            print(src, prov[src]["sha_matches_pinned"], ok, flush=True)
    cols = [f"ctx_mean_{f}" for f in feats] + [f"ctx_sd_{f}" for f in feats]
    out = pd.concat([d[["_source", "_row"]], pd.DataFrame(ctx, columns=cols)], axis=1)
    (PROJECT / "runs/phase3d").mkdir(parents=True, exist_ok=True); out.to_csv(PROJECT / "runs/phase3d/context_features.csv.gz", index=False)
    summ = dict(files=len(prov), all_sha_match=all(v["sha_matches_pinned"] for v in prov.values()), all_rows_equal=all(v["rows_equal"] for v in prov.values()),
                max_relative_diff=max(v['max_relative_diff'] for v in prov.values()), rows_with_no_preceding_context=int(np.isnan(ctx[:, 0]).sum()), k=K, per_file=prov)
    (PROJECT / "runs/phase3d/context_provenance.json").write_text(json.dumps(summ, indent=1))
    print({k: v for k, v in summ.items() if k != "per_file"})
    if not (summ["all_sha_match"] and summ["all_rows_equal"]):
        sys.exit("PROVENANCE CHECK FAILED")


if __name__ == "__main__":
    main()
