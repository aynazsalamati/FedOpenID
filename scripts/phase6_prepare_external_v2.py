"""Phase VI preparation v2: feature harmonization corrected to the published definition audit
(Eltaief, Discover Internet of Things 6:298, 2026, doi:10.1007/s43926-026-00582-6, Sect. 4.7.1 and Supplementary Table S4 / Sect. S8).
Primary schema: the audit's CONSISTENT features that belong to the frozen 37-feature internal schema (26). Sensitivity schema (predefined,
descriptive): primary + the 8 UNVERIFIED internal features (34). DEF-DIFF features (Tot sum, IAT, Number) are excluded everywhere.
Rebuilds one immutable CICIoMT2024 test cache holding exactly the 34 non-DEF-DIFF features (no model applied; counts only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from fedopenid.data.ciciomt2024 import column_aliases, load_split, scan  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.schema import LabelMapping  # noqa: E402

REF = "Eltaief A. Confirmatory evaluation of compact feature subsets for IoT intrusion detection with data leakage controls on CICIoT2023 and replication on CICIoMT2024. Discover Internet of Things 6, 298 (2026). doi:10.1007/s43926-026-00582-6; Sect. 4.7.1, Suppl. Table S4, Suppl. Sect. S8"
AUDIT = {**{f: "DEF-DIFF" for f in ["Tot sum", "IAT", "Number"]},
         **{f: "UNVERIFIED" for f in ["Header_Length", "Protocol Type", "Rate", "syn_count", "fin_count", "rst_count", "Tot size", "Variance"]}}
ROOT = PROJECT / "data/external/CICIoMT2024"; OUT = PROJECT / "data_manifests/exec_cache_ciciomt2024_test_v2"
if (OUT / "cache_metadata.json").exists():
    raise SystemExit("v2 cache exists; refusing to rebuild")
base = json.loads((PROJECT / "configs/feature_schema.json").read_text()); internal = base["features"]
cls = {f: AUDIT.get(f, "CONSISTENT") for f in internal + ["Time_To_Live", "IGMP"]}
primary = [f for f in internal if cls[f] == "CONSISTENT"]; unver = [f for f in internal if cls[f] == "UNVERIFIED"]; sens = [f for f in internal if f in primary or f in unver]
assert len(primary) == 26 and len(unver) == 8 and len(sens) == 34
common = dict(forbidden_inputs=base["forbidden_inputs"], dtype="float64", missing_policy=base["missing_policy"], evidence=REF,
              rule="Models trained exclusively on CICIoT2023; no scaler, threshold or bank is fitted on CICIoMT2024.")
for name, feats, sid, note in (("feature_schema_transfer_primary26.json", primary, "ciciot2023_to_ciciomt2024_primary_v2",
                                "Audit CONSISTENT features within the frozen internal schema. Time_To_Live (CICIoMT2024 'Duration') and IGMP are CONSISTENT but outside the confirmed method's 37-feature input space; Time_To_Live additionally requires a column rename and encodes network topology/OS, so both are not added."),
                               ("feature_schema_transfer_sens34.json", sens, "ciciot2023_to_ciciomt2024_sensitivity_v2",
                                "Predefined descriptive sensitivity analysis only: primary + the 8 audit-UNVERIFIED internal features (not shown to differ; not positively verified).")):
    (PROJECT / "configs" / name).write_text(json.dumps(dict(schema_id=sid, status="frozen (Phase VI v2)", features=feats, n_features=len(feats), note=note, **common), indent=1))
h = pd.read_csv(PROJECT / "configs/feature_harmonization.csv")
h["audit_class_eltaief2026"] = h.feature.map(cls).fillna("not in audit (absent in CICIoT2023 release)")
h["role_v2"] = np.select([h.feature.isin(primary), h.feature.isin(unver), h.audit_class_eltaief2026.eq("DEF-DIFF")],
                         ["primary", "sensitivity only", "excluded: defined differently"], "excluded: outside internal schema or absent")
h["evidence_v2"] = REF; h.to_csv(PROJECT / "configs/feature_harmonization_v2.csv", index=False)

OUT.mkdir(parents=True); mp = LabelMapping.load(); sc = scan(ROOT, mp, with_hash=True)
src = json.loads((PROJECT / "data_manifests/ciciomt2024/source_sha256.json").read_text())
assert dict(zip(sc.path, sc.sha256)) == src, "CICIoMT2024 files changed since the pinned inventory"
d = load_split(ROOT, "test", sens, mp, aliases=column_aliases(), inventory=sc)
inv = pd.read_csv(PROJECT / "data_manifests/ciciomt2024/inventory.csv"); exp = inv[inv.split == "test"].set_index("path").rows
assert d.groupby("_source").size().reindex(exp.index).eq(exp).all() and not set(d.columns) & set(AUDIT) - set(unver)
d["_order"] = np.arange(len(d)); d.to_pickle(OUT / "test.pkl", protocol=5); pd.testing.assert_frame_equal(pd.read_pickle(OUT / "test.pkl"), d, check_exact=True)
dev = pd.read_pickle(PROJECT / "data_manifests/exec_cache_dev_seen/known_roles.pkl")
seen = pd.read_csv(PROJECT / "data_manifests/ciciot2023_grouped_dev_seen/seen_holdout.csv.gz", float_precision="round_trip")
ov = {}
for nm, f in (("primary26", primary), ("sens34", sens)):
    hv = lambda x: pd.util.hash_pandas_object(x[f], index=False).to_numpy()
    o = np.isin(hv(d), np.unique(np.r_[hv(dev), hv(seen)])); ov[nm] = pd.Series(o).groupby(d._family.to_numpy()).sum().astype(int).to_dict()
meta = dict(dataset="CICIoMT2024 WiFi_and_MQTT official test split", features=sens, primary_features=primary, sensitivity_only=unver,
            excluded_def_diff=list(k for k, v in AUDIT.items() if v == "DEF-DIFF"), rows=int(len(d)), rows_by_family=d._family.value_counts().to_dict(),
            nonfinite_cells=int(d[sens].isna().sum().sum()), exact_overlap_with_ciciot2023_dev_rows=ov, files={"test.pkl": sha256_file(OUT / "test.pkl")},
            source_sha256=sha256_file(PROJECT / "data_manifests/ciciomt2024/source_sha256.json"), evidence=REF,
            note="No model applied; no feature statistic computed except non-finite and exact-overlap counts. Supersedes exec_cache_ciciomt2024_test (contained Tot sum).")
(OUT / "cache_metadata.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: meta[k] for k in ("rows", "nonfinite_cells", "exact_overlap_with_ciciot2023_dev_rows", "files")}, indent=1)); print("primary", primary)
