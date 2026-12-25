"""Phase IV: create the held-out SEEN split BEFORE any model fitting, preprocessing, bank construction or calibration.

Within every train-role capture (_source), rows are split 70% fit / 15% seen_cal / 15% seen_test with a fixed seed.
seen_cal and seen_test rows are REMOVED from the derived manifest and cache, so the engine (training, preprocessing,
client banks, quality/calibration) can never use them. Non-development manifest rows (reserved test roles) are copied
byte-for-byte as manifest metadata and their data are never opened.
Output: data_manifests/ciciot2023_grouped_dev_seen/{manifest.csv, development.csv.gz, cache_metadata.json, seen_holdout.csv.gz, split_metadata.json}
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "data_manifests/ciciot2023_grouped_dev"; DST = PROJECT / "data_manifests/ciciot2023_grouped_dev_seen"
SEED, FR = 20261219, (.70, .15, .15)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if (DST / "split_metadata.json").exists():
        raise SystemExit("seen split already exists; it is created exactly once")
    DST.mkdir(parents=True)
    m = pd.read_csv(SRC / "manifest.csv"); cache = pd.read_csv(SRC / "development.csv.gz", float_precision="round_trip")
    rng = np.random.default_rng(SEED); role = pd.Series("fit", index=cache.index)
    for src, g in cache[cache._split == "train"].groupby("_source", sort=True):
        ix = g.sort_values("_row").index.to_numpy()[rng.permutation(len(g))]; a, b = int(round(FR[0] * len(ix))), int(round((FR[0] + FR[1]) * len(ix)))
        role[ix[a:b]] = "seen_cal"; role[ix[b:]] = "seen_test"
    held = cache[role.isin(["seen_cal", "seen_test"])].assign(_seen_role=role[role.isin(["seen_cal", "seen_test"])])
    keep = cache[~cache.index.isin(held.index)]
    key = set(zip(held._source, held._row)); m2 = m[[k not in key for k in zip(m._source, m._row)]]
    assert len(m) - len(m2) == len(held)
    m2.to_csv(DST / "manifest.csv", index=False); keep.to_csv(DST / "development.csv.gz", index=False); held.to_csv(DST / "seen_holdout.csv.gz", index=False)
    meta = json.loads((SRC / "cache_metadata.json").read_text())
    meta.update(manifest_sha256=sha(DST / "manifest.csv"), cache_sha256=sha(DST / "development.csv.gz"), rows=len(keep),
                derived_from=dict(manifest_sha256=sha(SRC / "manifest.csv"), cache_sha256=sha(SRC / "development.csv.gz")))
    (DST / "cache_metadata.json").write_text(json.dumps(meta, indent=1))
    (DST / "split_metadata.json").write_text(json.dumps(dict(seed=SEED, fractions=dict(fit=FR[0], seen_cal=FR[1], seen_test=FR[2]), unit="within each train-role capture (_source)",
        rows=dict(fit=int((role == "fit").sum() - (cache._split != "train").sum()), seen_cal=int((held._seen_role == "seen_cal").sum()), seen_test=int((held._seen_role == "seen_test").sum())),
        seen_holdout_sha256=sha(DST / "seen_holdout.csv.gz"), note="created before any Phase IV fitting; seen rows never enter the engine",
        caveat="seen rows come from the same captures as fit rows: they measure within-capture recognition, not capture independence"), indent=1))
    print(json.loads((DST / "split_metadata.json").read_text())["rows"])


if __name__ == "__main__":
    main()
