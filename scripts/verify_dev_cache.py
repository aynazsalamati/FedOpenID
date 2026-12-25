"""Verify, once, that the development cache equals hash-verified raw CICIoT2023 rows (dev roles only; test rows never loaded)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.data.ciciot2023 import DEV_ROLES, load_manifest_rows, load_verified_cache, verify_cache_against_raw
from fedopenid.hashing import sha256_file
from fedopenid.schema import FeatureSchema, LabelMapping

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--manifest", required=True)
ap.add_argument("--cache", required=True); ap.add_argument("--source-sha256", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
schema, mapping = FeatureSchema.load(), LabelMapping.load()
src = json.loads(Path(a.source_sha256).read_text())
raw = load_manifest_rows(a.data, a.manifest, schema, mapping, roles=DEV_ROLES, verify_hash=True, source_sha256=src)
cache = load_verified_cache(a.cache, a.manifest, schema, mapping)
res = verify_cache_against_raw(cache, raw, schema.features)
res.update(manifest_sha256=sha256_file(a.manifest), cache_sha256=sha256_file(Path(a.cache) / "development.csv.gz"),
           source_sha256_file_sha256=sha256_file(a.source_sha256), source_files_pinned=int(raw["_source"].nunique()),
           raw_rows_hash_verified=int(raw["_hash_verified"].sum()), roles=list(DEV_ROLES), test_rows_loaded=False)
Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))
sys.exit(0 if res["identical"] and res["raw_rows_hash_verified"] == len(raw) else 1)
