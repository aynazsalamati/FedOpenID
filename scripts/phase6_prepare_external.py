"""Phase VI preparation (CICIoMT2024). No model is applied to CICIoMT2024 and no feature statistic is printed or used.
1. source_sha256.json from the verified inventory (data_manifests/ciciomt2024/inventory.csv).
2. Frozen transfer schema (35 features = feature_schema.json transfer_candidate) and final harmonization table.
3. Immutable test cache (official test split, 35 features via declared aliases; separate pickle, SHA-256 pinned); integrity counts only.
4. Exact-vector overlap of CICIoMT2024 test rows with CICIoT2023 development rows on the 35 features (counts only).
The official CICIoMT2024 train split is hashed but never loaded."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from fedopenid.data.ciciomt2024 import column_aliases, load_split, scan  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.schema import LabelMapping  # noqa: E402

ROOT = PROJECT / "data/external/CICIoMT2024"; MD = PROJECT / "data_manifests/ciciomt2024"; OUT = PROJECT / "data_manifests/exec_cache_ciciomt2024_test"
if (OUT / "cache_metadata.json").exists():
    raise SystemExit("external cache exists; refusing to rebuild")
inv = pd.read_csv(MD / "inventory.csv"); mp = LabelMapping.load()
sc = scan(ROOT, mp, with_hash=True)
assert sorted(sc.path) == sorted(inv.path) and dict(zip(sc.path, sc.sha256)) == dict(zip(inv.path, inv.sha256)), "files changed since inventory"
(MD / "source_sha256.json").write_text(json.dumps(dict(zip(inv.path, inv.sha256)), indent=1, sort_keys=True))

base = json.loads((PROJECT / "configs/feature_schema.json").read_text()); tc = base["transfer_candidate"]
schema = dict(schema_id="ciciot2023_to_ciciomt2024_v1", status="frozen (Phase VI preparation)", features=tc["features"], n_features=len(tc["features"]),
              forbidden_inputs=base["forbidden_inputs"], excluded=dict(tc["excluded"], **{"Time_To_Live": "absent in CICIoMT2024", "IGMP": "not in the internal schema"}),
              dtype="float64", missing_policy=base["missing_policy"], rule=tc["rule"],
              verification="Header names identical in all 72 CICIoMT2024 files (one 45-column header) and in CICIoT2023 (39 columns); both are CIC DPKT-based per-window packet features with identical documented names. Values were not inspected.")
(PROJECT / "configs/feature_schema_transfer35.json").write_text(json.dumps(schema, indent=1))
h = pd.read_csv(PROJECT / "configs/feature_harmonization.csv"); hdr = pd.read_csv(ROOT / inv.path.iloc[0], nrows=0).columns.str.strip().tolist()
h["ciciomt2024_header_present"] = h.ciciomt2024_column.isin(hdr) | h.feature.isin(hdr)
h["semantic_equivalence_final"] = np.where(h.feature.isin(tc["features"]), "VERIFIED (name, documented definition, same CIC extractor; values not used)",
                                           np.where(h.feature.isin(tc["excluded"]), "EXCLUDED (HIGH risk: definition not verifiable)", "EXCLUDED (not in internal schema or absent in one dataset)"))
h["decision_transfer_final"] = np.where(h.feature.isin(tc["features"]), "use", "exclude")
h.to_csv(PROJECT / "configs/feature_harmonization_final.csv", index=False)

OUT.mkdir(parents=True)
d = load_split(ROOT, "test", tc["features"], mp, aliases=column_aliases(), inventory=sc)
per_file = d.groupby("_source").size(); exp = inv[inv.split == "test"].set_index("path").rows
assert per_file.reindex(exp.index).eq(exp).all(), "test row counts differ from inventory"
d["_order"] = np.arange(len(d)); d.to_pickle(OUT / "test.pkl", protocol=5)
back = pd.read_pickle(OUT / "test.pkl"); pd.testing.assert_frame_equal(back, d, check_exact=True)
nonfinite = int(d[tc["features"]].isna().sum().sum())

dev = pd.read_pickle(PROJECT / "data_manifests/exec_cache_dev_seen/known_roles.pkl")
seen = pd.read_csv(PROJECT / "data_manifests/ciciot2023_grouped_dev_seen/seen_holdout.csv.gz", float_precision="round_trip")
hv = lambda x: pd.util.hash_pandas_object(x[tc["features"]], index=False).to_numpy()
devh = np.unique(np.r_[hv(dev), hv(seen)]); ov = np.isin(hv(d), devh)
overlap = pd.DataFrame(dict(f=d._family, o=ov)).groupby("f").o.agg(["sum", "size"]).rename(columns={"sum": "rows_with_vector_in_ciciot2023_dev", "size": "rows"})
overlap.to_csv(OUT / "overlap_with_ciciot2023_dev.csv")
meta = dict(dataset="CICIoMT2024 WiFi_and_MQTT, official test split", root=str(ROOT), schema="configs/feature_schema_transfer35.json",
            schema_sha256=sha256_file(PROJECT / "configs/feature_schema_transfer35.json"), source_sha256=sha256_file(MD / "source_sha256.json"),
            rows=int(len(d)), rows_by_family=d._family.value_counts().to_dict(), nonfinite_cells=nonfinite,
            files={"test.pkl": sha256_file(OUT / "test.pkl")}, loader="fedopenid.data.ciciomt2024.load_split(test)",
            note="train split hashed, never loaded. No model applied; no feature statistic computed except non-finite count.")
(OUT / "cache_metadata.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: meta[k] for k in ("rows", "rows_by_family", "nonfinite_cells", "files")}, indent=1)); print(overlap.to_string())
