"""Plan v1.3 (execution-only): build the immutable execution cache for a manifest with the engine's own raw loader
(load_manifest_rows, roles=ROLES, source and row hashes verified). Known-role rows and reserved test rows are written to separate
pickles; reload equality (values, dtypes, order) is asserted. Refuses to overwrite.
    .venv\\Scripts\\python.exe scripts/phase5_build_exec_cache.py --manifest M --out DIR
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from fedopenid.data.ciciot2023 import ROLES, load_manifest_rows  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402
RAW = "<RAW_DATA_ROOT>cloud-iot-ids/data/CICIoT2023/raw_csv"; SRC = PROJECT / "data_manifests/ciciot2023_source_sha256.json"
ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
out = PROJECT / a.out
if (out / "cache_metadata.json").exists():
    raise SystemExit("execution cache exists; refusing to overwrite")
out.mkdir(parents=True, exist_ok=True)
d = load_manifest_rows(RAW, PROJECT / a.manifest, FeatureSchema.load(None), LabelMapping.load(), roles=ROLES, verify_hash=True,
                       source_sha256=json.loads(SRC.read_text()), progress=lambda m: None)
assert d["_hash_verified"].all()
d = d.assign(_order=range(len(d))); files = {}
for name, part in (("known_roles.pkl", d[~d._split.eq("test")]), ("reserved_test.pkl", d[d._split.eq("test")])):
    part.to_pickle(out / name, protocol=5); back = pd.read_pickle(out / name)
    pd.testing.assert_frame_equal(back, part, check_exact=True); files[name] = sha256_file(out / name)
meta = dict(manifest=a.manifest, manifest_sha256=sha256_file(PROJECT / a.manifest), source_sha256_file=sha256_file(SRC), raw_root=RAW,
            rows=len(d), rows_by_role=d._split.value_counts().to_dict(), columns=[c for c in d.columns if c != "_order"],
            dtypes={c: str(t) for c, t in d.dtypes.items()}, files=files, loader="fedopenid.data.ciciot2023.load_manifest_rows(roles=ROLES, verify_hash=True)")
(out / "cache_metadata.json").write_text(json.dumps(meta, indent=1)); print(json.dumps({k: meta[k] for k in ("rows", "rows_by_role", "files")}))
