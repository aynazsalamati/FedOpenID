"""Full-release audit of a local CICIoT2023 per-pcap CSV collection (read-only).

Outputs (in --out):
  release_inventory.csv       relative path, folder label, family, bytes, sha256, rows, header hash
  source_sha256.json          {manifest-style source: sha256} for hash-pinned loading
  feature_statistics.csv      per-feature count/missing/inf/min/max/mean/std over the full release
  duplicates.json             exact feature-only, feature+label, contradictory and near duplicates;
                              cross-file and cross-role overlap under the historical file split
  manifest_verification.json  historical manifest row-hash verification (all roles, hash only)
"""
from __future__ import annotations

import argparse
import hashlib
import zlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.hashing import historical_row_hash, sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping, LabelMappingError  # noqa: E402

CHUNK = 100_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-prefix", default="CSV\\CSV\\")
    a = ap.parse_args()
    root = Path(a.root); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    schema = FeatureSchema.load(); mapping = LabelMapping.load(); F = list(schema.features)
    manifest = pd.read_csv(a.manifest)
    assign = manifest.groupby("_source")["_split"].first().to_dict()
    files = sorted(root.rglob("*.csv"))
    inv, src_hash = [], {}
    stats = {f: dict(n=0, missing=0, inf=0, min=np.inf, max=-np.inf, s=0.0, ss=0.0) for f in F}
    fh_all, flh_all, near_all, lab_all, file_all = [], [], [], [], []
    fam_codes = {f: i for i, f in enumerate(mapping.families)}
    ver = dict(checked=0, matched=0, mismatched=0, by_role=defaultdict(lambda: [0, 0]), mismatch_examples=[])
    t0 = time.time()
    for fi, path in enumerate(files):
        rel = path.relative_to(root).as_posix()
        label = path.parent.name if path.parent != root else None
        try:
            family = mapping.ciciot_family(label) if label else None
        except LabelMappingError:
            family = None
        digest = sha256_file(path)
        header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
        source = a.manifest_prefix + rel.replace("/", "\\")
        src_hash[source] = digest
        wanted = manifest[manifest["_source"].eq(source)].set_index("_row").sort_index()
        rows = 0
        for block in pd.read_csv(path, chunksize=CHUNK):
            block.columns = block.columns.astype(str).str.strip()
            raw = block[F]
            x = raw.apply(pd.to_numeric, errors="coerce")
            v = x.to_numpy(dtype=np.float64)
            isinf = np.isinf(v); v = np.where(isinf, np.nan, v)
            for j, f in enumerate(F):
                col = v[:, j]; ok = ~np.isnan(col); st = stats[f]
                st["n"] += int(ok.sum()); st["missing"] += int((~ok).sum()); st["inf"] += int(isinf[:, j].sum())
                if ok.any():
                    st["min"] = min(st["min"], float(col[ok].min())); st["max"] = max(st["max"], float(col[ok].max()))
                    st["s"] += float(col[ok].sum()); st["ss"] += float((col[ok] ** 2).sum())
            if family is not None:
                vv = v + 0.0
                fh = pd.util.hash_pandas_object(pd.DataFrame(vv), index=False).to_numpy()
                with np.errstate(all="ignore"):
                    mag = np.where((vv == 0) | np.isnan(vv), 0, np.floor(np.log10(np.abs(vv))))
                    near = np.round(vv / 10 ** mag, 3) * 10 ** mag  # 4 significant digits
                nh = pd.util.hash_pandas_object(pd.DataFrame(near), index=False).to_numpy()
                code = fam_codes[family]
                fh_all.append(fh); near_all.append(nh)
                lab_all.append(np.full(len(fh), code, dtype=np.int8)); file_all.append(np.full(len(fh), fi, dtype=np.int16))
                flh_all.append(pd.util.hash_pandas_object(pd.DataFrame({"f": fh, "l": np.full(len(fh), zlib.crc32(label.encode()), dtype=np.int64)}), index=False).to_numpy())
            if len(wanted):
                idx = wanted.index[(wanted.index >= rows) & (wanted.index < rows + len(block))]
                if len(idx):
                    xs = x.replace([np.inf, -np.inf], np.nan).iloc[idx.to_numpy() - rows].reset_index(drop=True)
                    h = historical_row_hash(xs, pd.Series([label] * len(xs)), pd.Series([family] * len(xs)))
                    exp = wanted.loc[idx, "_hash"].astype("uint64").to_numpy()
                    ok = h == exp
                    role = assign.get(source, "?")
                    ver["checked"] += len(ok); ver["matched"] += int(ok.sum()); ver["mismatched"] += int((~ok).sum())
                    ver["by_role"][role][0] += len(ok); ver["by_role"][role][1] += int(ok.sum())
                    if (~ok).any() and len(ver["mismatch_examples"]) < 20:
                        ver["mismatch_examples"].append({"source": source, "rows": idx[~ok].tolist()[:5]})
            rows += len(block)
        inv.append(dict(path=rel, folder_label=label, family=family, bytes=path.stat().st_size, sha256=digest, rows=rows,
                        n_columns=len(header), header_sha256=hashlib.sha256(",".join(header).encode()).hexdigest(),
                        has_all_schema_features=set(F).issubset(header), in_manifest=bool(len(wanted)),
                        historical_role=assign.get(source)))
        print(f"[{fi+1}/{len(files)}] {rel} rows={rows} {time.time()-t0:.0f}s", flush=True)
    inv = pd.DataFrame(inv); inv.to_csv(out / "release_inventory.csv", index=False)
    (out / "source_sha256.json").write_text(json.dumps(src_hash, indent=1), encoding="utf8")
    srows = []
    for f, st in stats.items():
        mean = st["s"] / st["n"] if st["n"] else None
        std = float(np.sqrt(max(st["ss"] / st["n"] - mean ** 2, 0))) if st["n"] else None
        srows.append(dict(feature=f, count=st["n"], missing=st["missing"], inf=st["inf"], min=st["min"], max=st["max"], mean=mean, std=std))
    pd.DataFrame(srows).to_csv(out / "feature_statistics.csv", index=False)
    # duplicate analysis over labelled files (top-level duplicate files are excluded from analysis)
    fh = np.concatenate(fh_all); lab = np.concatenate(lab_all); fil = np.concatenate(file_all); nh = np.concatenate(near_all)
    flh = np.concatenate(flh_all)
    del fh_all, near_all, lab_all, file_all, flh_all
    def dup_summary(h):
        u, inv_, cnt = np.unique(h, return_inverse=True, return_counts=True)
        return int(len(h)), int(len(u)), int((cnt[inv_] > 1).sum()), u, inv_, cnt
    n, nu, ndup, u, inv_, cnt = dup_summary(fh)
    order = np.argsort(inv_, kind="stable"); g = inv_[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    labmin = np.minimum.reduceat(lab[order], starts); labmax = np.maximum.reduceat(lab[order], starts)
    contradictory_groups = int((labmin != labmax).sum())
    contradictory_rows = int(cnt[labmin != labmax].sum())
    filmin = np.minimum.reduceat(fil[order], starts); filmax = np.maximum.reduceat(fil[order], starts)
    cross_file_groups = int((filmin != filmax).sum())
    roles = inv["historical_role"].fillna("none").to_numpy()
    rmin_role = roles[filmin]; rmax_role = roles[filmax]
    cross_role = int(((filmin != filmax) & (rmin_role != rmax_role)).sum())
    fam_names = mapping.families
    contra_pairs = defaultdict(int)
    for lo, hi in zip(labmin[labmin != labmax], labmax[labmin != labmax]):
        contra_pairs[f"{fam_names[lo]}|{fam_names[hi]}"] += 1
    nn, nnu, nndup, *_ = dup_summary(nh)
    fl_n, fl_u, fl_dup, *_ = dup_summary(flh)
    dup = dict(rows_analysed=n, files_analysed=int(inv["family"].notna().sum()),
               excluded_files=inv.loc[inv["family"].isna(), "path"].tolist(),
               feature_only=dict(unique=nu, rows_in_duplicate_groups=ndup, duplicate_rows_beyond_first=n - nu),
               feature_and_label=dict(unique=fl_u, duplicate_rows_beyond_first=fl_n - fl_u),
               contradictory_identical_inputs=dict(groups=contradictory_groups, rows=contradictory_rows, family_pairs=dict(contra_pairs)),
               cross_file_duplicate_groups=cross_file_groups,
               cross_historical_role_duplicate_groups_approx=cross_role,
               near_duplicates_4_significant_digits=dict(unique=nnu, duplicate_rows_beyond_first=nn - nnu),
               note=("Feature-only hash uses the 37 frozen features in float64. Cross-role counts compare the "
                     "lowest and highest file index of each duplicate group only (lower bound). Near duplicates "
                     "round every feature to 4 significant digits; they are investigated, not removed."))
    (out / "duplicates.json").write_text(json.dumps(dup, indent=2), encoding="utf8")
    ver["by_role"] = {k: {"checked": v[0], "matched": v[1]} for k, v in ver["by_role"].items()}
    ver["pandas"] = pd.__version__; ver["numpy"] = np.__version__
    ver["manifest_sha256"] = sha256_file(a.manifest)
    (out / "manifest_verification.json").write_text(json.dumps(ver, indent=2), encoding="utf8")
    print(json.dumps({"files": len(files), "rows": int(inv["rows"].sum()), "manifest": {k: ver[k] for k in ("checked", "matched", "mismatched")}, "duplicates": dup}, indent=1, default=str))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
