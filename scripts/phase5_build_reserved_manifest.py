"""Plan v1.2 correction 1: build and hash-pin the reserved CICIoT2023 test manifest (approved Phase V).

Reuses the FROZEN grouped-protocol code unchanged (scripts/build_grouped_manifest.py: assign_groups, sample_rows; seed 2027).
Reserved groups are re-derived and must equal the stored group_assignment.csv. Row caps = historical test counts
(data_manifests/ciciot2023_file_pilot/counts.csv): Benign 118, DDoS 1250, Recon 1000 (2,368 rows). No feature values are
written: the manifest holds (_source, _row, _hash, labels, role) only. Integrity and overlap checks are reported, never acted on.

    .venv\\Scripts\\python.exe scripts/phase5_build_reserved_manifest.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "scripts"))
from build_grouped_manifest import AUDIT, CFG, HIST, PREFIX, assign_groups, sample_rows  # noqa: E402
from fedopenid.data.ciciot2023 import load_manifest_rows  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402

DEV = PROJECT / "data_manifests/ciciot2023_grouped_dev"
SEEN = PROJECT / "data_manifests/ciciot2023_grouped_dev_seen"
OUT = PROJECT / "data_manifests/ciciot2023_grouped_confirm"
ROOT = Path("<RAW_DATA_ROOT>cloud-iot-ids/data/CICIoT2023/raw_csv")
EXPECTED = {"Benign": ["Benign_Final/BenignTraffic.pcap.csv"], "DDoS": ["DDoS-HTTP_Flood", "DDoS-SynonymousIP_Flood"], "Recon": ["Recon-HostDiscovery"]}
EXPECTED_ROWS = {"Benign": 118, "DDoS": 1250, "Recon": 1000}


def main():
    if (OUT / "reserved_metadata.json").exists():
        raise SystemExit("reserved manifest already built; refusing to rebuild")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text()); files = pd.read_csv(AUDIT / "files.csv")
    src_sha = json.loads((PROJECT / "data_manifests/ciciot2023_source_sha256.json").read_text())
    groups = assign_groups(cfg, files)
    stored = pd.read_csv(DEV / "group_assignment.csv")
    assert groups.reset_index(drop=True).equals(stored), "re-derived group assignment differs from the stored one"
    res = groups[groups.role == "reserved_test"]
    got = {f: sorted(g.group) for f, g in res.groupby("family")}
    assert got == EXPECTED, f"reserved groups {got} != {EXPECTED}"
    caps = pd.read_csv(HIST / "counts.csv").set_index(["_split", "_family"])["rows"]
    caps_t = pd.Series({("train", f): int(caps.loc[("test", f)]) for f in got})  # frozen sampler reads caps by role key
    assert caps_t.droplevel(0).to_dict() == EXPECTED_ROWS
    t = sample_rows(cfg, files, res.assign(role="train"), caps_t, ROOT, FeatureSchema.load(), LabelMapping.load(), src_sha)
    t["_split"] = "test"
    assert len(t) == 2368 and t._hash.notna().all()

    # ---------------- integrity and overlap checks (reported, not acted on)
    seen_m = pd.read_csv(SEEN / "manifest.csv"); seen_h = pd.read_csv(SEEN / "seen_holdout.csv.gz", usecols=["_source", "_row"])
    dev_sources = set(seen_m._source) | set(seen_h._source)
    fmap = dict(zip(PREFIX + files.path.str.replace("/", "\\"), files.file))
    z = np.load(AUDIT / "arrays.npz"); h, fidx, pos = z["h"], z["fidx"], z["pos"]
    order = np.lexsort((pos, fidx)); key = fidx[order].astype(np.int64) * (1 << 31) + pos[order]; ho = h[order]

    def vec(src, row):
        k = pd.Series(src).map(fmap).to_numpy(np.int64) * (1 << 31) + np.asarray(row, np.int64); i = np.searchsorted(key, k)
        assert np.array_equal(key[i], k); return ho[i]
    tv = vec(t._source, t._row)
    dev_rows = pd.concat([seen_m[["_source", "_row", "_split"]], seen_h.assign(_split="seen")])
    dv = vec(dev_rows._source, dev_rows._row)
    dev_files = set(files.file[(PREFIX + files.path.str.replace("/", "\\")).isin(dev_sources)])
    fh = np.unique(h[np.isin(fidx, list(dev_files))])
    per = []
    for fine, g in t.assign(v=tv).groupby("_fine"):
        per.append(dict(capture=fine, rows=len(g), files=g._source.nunique(),
                        exact_duplicate_of_sampled_dev_row=int(np.isin(g.v, dv).sum()),
                        vector_in_any_development_file=int(np.isin(g.v, fh).sum()),
                        duplicates_within_reserved=int(g.v.duplicated().sum())))
    per = pd.DataFrame(per)
    dup_by_role = {r: int(np.isin(tv, dv[dev_rows._split.to_numpy() == r]).sum()) for r in sorted(dev_rows._split.unique())}
    checks = dict(group_assignment_reproduced=True, reserved_groups=got, rows=int(len(t)),
                  reserved_sources_in_development_roles=sorted(set(t._source) & dev_sources),
                  reserved_source_files=sorted(t._source.unique()),
                  source_files_sha256_verified=True, exact_duplicates_by_dev_role=dup_by_role,
                  per_capture=per.to_dict("records"))

    # ---------------- combined manifest = frozen dev_seen manifest + reserved test rows
    m = pd.concat([seen_m, t[["_source", "_row", "_hash", "_fine", "_family", "_split"]]], ignore_index=True).sort_values(["_source", "_row"])
    m.to_csv(OUT / "manifest.csv", index=False)
    v = load_manifest_rows(ROOT, OUT / "manifest.csv", FeatureSchema.load(), LabelMapping.load(), roles=("test",), verify_hash=True,
                           source_sha256=src_sha, progress=lambda s: None)
    checks.update(test_rows_reloaded=int(len(v)), all_test_row_hashes_verified=bool(v["_hash_verified"].all()))
    assert checks["all_test_row_hashes_verified"] and len(v) == 2368
    m.groupby(["_split", "_family"]).size().rename("rows").reset_index().to_csv(OUT / "counts.csv", index=False)
    per.to_csv(OUT / "reserved_overlap_checks.csv", index=False)
    meta = dict(protocol=str(CFG.relative_to(PROJECT)), protocol_sha256=sha256_file(CFG), seed=cfg["assignment_seed"],
                derived_from=str((SEEN / "manifest.csv").relative_to(PROJECT)), derived_from_sha256=sha256_file(SEEN / "manifest.csv"),
                manifest_sha256=sha256_file(OUT / "manifest.csv"), checks=checks,
                note="Reserved rows are role 'test' and are excluded by the engine from fitting, preprocessing, calibration and banks.")
    (OUT / "reserved_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
