"""Exact feature-overlap / leakage audit of the CICIoT2023 per-pcap CSV release (Phase II, section 2D).

Counting conventions (every number in the output states which one it uses):
  * row            one CSV data row
  * vector         one distinct 37-feature vector (float64, +-inf -> NaN, NaN == NaN), i.e. one duplicate group.
                   Identity is a 64-bit hash (pandas.util.hash_pandas_object, identical to scripts/audit_ciciot2023_release.py);
                   expected number of collisions among ~2.1e7 distinct vectors is ~1e-5.
  * family / fine  historical label definitions (configs/label_mapping.json); nothing is merged, deleted or relabelled.
  * role           historical file-level role of the file containing the row (manifest file assignment); every labelled
                   file has exactly one role. "manifest role" = role of the row if the row itself is in the 34,000-row manifest.

Outputs (in --out):
  overlap_audit.json          all counts
  family_pair_rows.csv        rows of family A whose vector also occurs with family B (A != B)
  family_pair_vectors.csv     vectors carrying both A and B
  role_pair_rows.csv          rows in role-R files whose vector also occurs in a role-S file
  per_fine_label.csv          per fine label: rows, rows sharing a vector with another family / another file / another role
  top_ddos_dos_vectors.csv    the largest DDoS&DoS vectors with their feature values and composition
  arrays.npz                  per-row hash, family, fine label, file, role, manifest role, row position (for re-analysis)

    .venv\\Scripts\\python.exe -I scripts/audit_overlap.py --root <CICIoT2023 raw_csv> --out runs/dataset_audit/overlap_phase2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402

CHUNK = 100_000
ROLES = ["train", "val", "cal", "dev_unknown", "test"]


def feature_hash(block, F):
    v = block[F].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    v = np.where(np.isinf(v), np.nan, v) + 0.0
    return pd.util.hash_pandas_object(pd.DataFrame(v), index=False).to_numpy()


def scan(root, F, mapping, manifest, pinned, prefix):
    assign = manifest.groupby("_source")["_split"].first().to_dict()
    mrows = {s: g.set_index("_row")["_split"] for s, g in manifest.groupby("_source")}
    files = [p for p in sorted(root.rglob("*.csv")) if p.parent != root]  # top-level duplicate excluded (see DATASET_AUDIT.json)
    fines = sorted({p.parent.name for p in files})
    cols = {k: [] for k in ("h", "fam", "fine", "fidx", "role", "mrole", "pos")}
    finfo = []
    t0 = time.time()
    for fi, p in enumerate(files):
        rel = p.relative_to(root).as_posix(); src = prefix + rel.replace("/", "\\")
        digest = sha256_file(p)
        if pinned.get(src) != digest:
            raise SystemExit(f"{rel}: sha256 {digest} does not match pinned {pinned.get(src)}")
        fine = p.parent.name; fam = mapping.families.index(mapping.ciciot_family(fine))
        role = assign[src]; ms = mrows.get(src)
        n = 0
        for block in pd.read_csv(p, chunksize=CHUNK):
            block.columns = block.columns.astype(str).str.strip()
            k = len(block)
            cols["h"].append(feature_hash(block, F))
            cols["pos"].append(np.arange(n, n + k, dtype=np.int32))
            mr = np.full(k, -1, dtype=np.int8)
            if ms is not None:
                sel = ms[(ms.index >= n) & (ms.index < n + k)]
                mr[sel.index.to_numpy() - n] = [ROLES.index(r) for r in sel.to_numpy()]
            cols["mrole"].append(mr)
            n += k
        for key, val, dt in (("fam", fam, np.int8), ("fine", fines.index(fine), np.int8), ("fidx", fi, np.int16), ("role", ROLES.index(role), np.int8)):
            cols[key].append(np.full(n, val, dtype=dt))
        finfo.append(dict(file=fi, path=rel, fine=fine, family=mapping.families[fam], role=role, rows=n, sha256=digest))
        print(f"[{fi + 1}/{len(files)}] {rel} rows={n} {time.time() - t0:.0f}s", flush=True)
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    return arr, pd.DataFrame(finfo), fines


def popcount(x):
    x = x.astype(np.uint64); c = np.zeros(len(x), dtype=np.int64)
    while x.any():
        c += (x & np.uint64(1)).astype(np.int64); x >>= np.uint64(1)
    return c


def analyse(a, finfo, fines, families, F, root):
    N = len(a["h"])
    order = np.argsort(a["h"], kind="stable")
    hs = a["h"][order]
    starts = np.r_[0, np.flatnonzero(hs[1:] != hs[:-1]) + 1]
    G = len(starts); size = np.diff(np.r_[starts, N])
    gid = np.repeat(np.arange(G, dtype=np.int64), size)          # group of each sorted row
    fam = a["fam"][order].astype(np.int64); fine = a["fine"][order].astype(np.int64)
    role = a["role"][order].astype(np.int64); mrole = a["mrole"][order].astype(np.int64); fil = a["fidx"][order].astype(np.int64)
    one = np.uint64(1)
    fmask = np.bitwise_or.reduceat(np.left_shift(one, fam.astype(np.uint64)), starts)
    finemask = np.bitwise_or.reduceat(np.left_shift(one, fine.astype(np.uint64)), starts)
    rmask = np.bitwise_or.reduceat(np.left_shift(one, role.astype(np.uint64)), starts)
    mmask = np.bitwise_or.reduceat(np.where(mrole >= 0, np.left_shift(one, np.maximum(mrole, 0).astype(np.uint64)), np.uint64(0)), starts)
    # distinct files per vector
    key = gid * 1024 + fil
    key.sort(kind="stable")
    uk = np.r_[True, key[1:] != key[:-1]]
    nfiles = np.bincount(key[uk] // 1024, minlength=G)
    del key, uk
    nfam = popcount(fmask); nrole = popcount(rmask)
    rf = fmask[gid]; rr = rmask[gid]; rfine = finemask[gid]
    fam_bit = np.left_shift(one, fam.astype(np.uint64)); role_bit = np.left_shift(one, role.astype(np.uint64))
    other_fam = (rf & ~fam_bit) != 0
    other_role = (rr & ~role_bit) != 0
    multi_file = nfiles[gid] > 1
    dup = size[gid] > 1
    D, S = families.index("DDoS"), families.index("DoS")
    both = ((fmask >> np.uint64(D)) & one).astype(bool) & ((fmask >> np.uint64(S)) & one).astype(bool)
    exactly_two = both & (nfam == 2)
    # legacy convention reproduced: min/max family code of the group
    fmin = np.minimum.reduceat(fam, starts); fmax = np.maximum.reduceat(fam, starts)
    legacy_ddos_dos = int(((fmin == min(D, S)) & (fmax == max(D, S))).sum())

    fam_rows = np.bincount(fam, minlength=len(families))
    out = dict(
        conventions=__doc__.split("Outputs")[0].strip(),
        rows=int(N), distinct_vectors=int(G),
        exact_feature_duplicates=dict(
            vectors_occurring_more_than_once=int((size > 1).sum()), rows_in_such_vectors=int(dup.sum()),
            rows_beyond_first_occurrence=int(N - G), largest_vector_rows=int(size.max())),
        contradictory_labels=dict(
            vectors_with_more_than_one_family=int((nfam > 1).sum()), rows_in_such_vectors=int(other_fam.sum()),
            vectors_with_3_or_more_families=int((nfam >= 3).sum()),
            vectors_with_more_than_one_fine_label=int((popcount(finemask) > 1).sum())),
        ddos_dos=dict(
            vectors_carrying_both_DDoS_and_DoS=int(both.sum()),
            vectors_carrying_exactly_DDoS_and_DoS_only=int(exactly_two.sum()),
            legacy_min_max_pair_count_reproduced=legacy_ddos_dos,
            legacy_number_reported=477097,
            rows_in_vectors_carrying_both=int(both[gid].sum()),
            DDoS_rows_affected=int((both[gid] & (fam == D)).sum()), DDoS_rows_total=int(fam_rows[D]),
            DoS_rows_affected=int((both[gid] & (fam == S)).sum()), DoS_rows_total=int(fam_rows[S]),
            other_family_rows_in_those_vectors=int((both[gid] & (fam != D) & (fam != S)).sum())),
        cross_file=dict(vectors_in_more_than_one_file=int((nfiles > 1).sum()), rows_in_such_vectors=int(multi_file.sum()),
                        vectors_in_more_than_one_file_same_fine_label_only=int(((nfiles > 1) & (popcount(finemask) == 1)).sum())),
        cross_partition=dict(vectors_in_more_than_one_role=int((nrole > 1).sum()), rows_sharing_vector_with_another_role=int(other_role.sum())),
    )
    d = out["ddos_dos"]
    d["DDoS_fraction_affected"] = d["DDoS_rows_affected"] / d["DDoS_rows_total"]
    d["DoS_fraction_affected"] = d["DoS_rows_affected"] / d["DoS_rows_total"]
    # per-family affected rows
    out["per_family"] = {f: dict(rows=int(fam_rows[i]),
                                 rows_vector_shared_with_other_family=int(other_fam[fam == i].sum()),
                                 fraction_shared_with_other_family=float(other_fam[fam == i].mean()) if fam_rows[i] else None,
                                 rows_exact_duplicates=int(dup[fam == i].sum()))
                         for i, f in enumerate(families)}
    # pair matrices
    K = len(families)
    pr = np.zeros((K, K), dtype=np.int64); pv = np.zeros((K, K), dtype=np.int64)
    for i in range(K):
        sel = fam == i
        for j in range(K):
            if i != j:
                pr[i, j] = int((sel & ((rf >> np.uint64(j)) & one).astype(bool)).sum())
                pv[i, j] = int((((fmask >> np.uint64(i)) & one).astype(bool) & ((fmask >> np.uint64(j)) & one).astype(bool)).sum())
    fam_pair_rows = pd.DataFrame(pr, index=families, columns=families)
    fam_pair_vec = pd.DataFrame(pv, index=families, columns=families)
    R = len(ROLES); rp = np.zeros((R, R), dtype=np.int64)
    for i in range(R):
        sel = role == i
        for j in range(R):
            if i != j:
                rp[i, j] = int((sel & ((rr >> np.uint64(j)) & one).astype(bool)).sum())
    role_pair = pd.DataFrame(rp, index=ROLES, columns=ROLES)
    # same-fine-label leakage across roles: row's vector occurs in a file of another role with the SAME fine label
    same_label_other_role = other_role & (rfine == np.left_shift(one, fine.astype(np.uint64)))
    out["cross_partition"]["rows_sharing_vector_with_another_role_same_fine_label_only"] = int(same_label_other_role.sum())
    tr = ((rr >> np.uint64(ROLES.index("train"))) & one).astype(bool)
    for r in ("val", "cal", "test", "dev_unknown"):
        s = role == ROLES.index(r)
        out["cross_partition"][f"{r}_role_rows_with_vector_in_a_train_role_file"] = int((s & tr).sum())
        out["cross_partition"][f"{r}_role_rows_total"] = int(s.sum())
    # manifest rows (34,000)
    m = mrole >= 0
    mtrain = ((mmask >> np.uint64(ROLES.index("train"))) & one).astype(bool)[gid]
    man = {}
    for r in ROLES:
        s = mrole == ROLES.index(r)
        man[r] = dict(rows=int(s.sum()),
                      vector_occurs_with_other_family_anywhere_in_release=int((s & other_fam).sum()),
                      vector_occurs_in_any_train_role_file=int((s & tr).sum()) if r != "train" else None,
                      vector_occurs_in_manifest_train_rows=int((s & mtrain).sum()) if r != "train" else None)
    for r in ROLES:
        for i, f in enumerate(families):
            s = (mrole == ROLES.index(r)) & (fam == i)
            if s.any():
                man[r].setdefault("by_family_other_family_anywhere", {})[f] = [int((s & other_fam).sum()), int(s.sum())]
    out["historical_manifest_rows"] = man
    out["manifest_rows_total"] = int(m.sum())
    # per fine label
    pf = []
    for i, fl in enumerate(fines):
        s = fine == i
        pf.append(dict(fine=fl, family=families[int(fam[s][0])], files=int(finfo[finfo.fine == fl].shape[0]), rows=int(s.sum()),
                       rows_exact_duplicate=int((s & dup).sum()), rows_other_family=int((s & other_fam).sum()),
                       rows_other_file=int((s & multi_file).sum()), rows_other_role=int((s & other_role).sum()),
                       rows_other_role_same_fine=int((s & same_label_other_role).sum())))
    per_fine = pd.DataFrame(pf)
    # largest DDoS&DoS vectors with feature values
    top = np.argsort(-np.where(both, size, 0))[:15]
    first_row_sorted = starts[top]
    rows_meta = []
    for g, sr in zip(top, first_row_sorted):
        orig = order[sr]; fidx = int(a["fidx"][orig]); pos = int(a["pos"][orig])
        path = root / finfo.loc[fidx, "path"]
        rec = pd.read_csv(path, skiprows=range(1, pos + 1), nrows=1)
        rec.columns = rec.columns.astype(str).str.strip()
        sl = slice(starts[g], starts[g] + size[g])
        comp = {families[k]: int(c) for k, c in enumerate(np.bincount(fam[sl], minlength=K)) if c}
        rows_meta.append(dict(rows=int(size[g]), files=int(nfiles[g]), roles=int(nrole[g]), composition=json.dumps(comp),
                              **{f: rec[f].iloc[0] for f in F}))
    top_df = pd.DataFrame(rows_meta)
    # concentration: share of affected DDoS/DoS rows covered by the largest vectors
    bs = np.sort(size[both])[::-1]
    out["ddos_dos"]["rows_covered_by_top_10_vectors"] = int(bs[:10].sum())
    out["ddos_dos"]["rows_covered_by_top_1000_vectors"] = int(bs[:1000].sum())
    out["ddos_dos"]["median_rows_per_vector"] = float(np.median(bs)) if len(bs) else None
    return out, fam_pair_rows, fam_pair_vec, role_pair, per_fine, top_df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(PROJECT / "data_manifests/ciciot2023_file_pilot/manifest.csv"))
    ap.add_argument("--source-sha256", default=str(PROJECT / "data_manifests/ciciot2023_source_sha256.json"))
    ap.add_argument("--manifest-prefix", default="CSV\\CSV\\")
    ap.add_argument("--reuse-arrays", action="store_true", help="skip the scan and analyse OUT/arrays.npz")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    F = list(FeatureSchema.load().features); mapping = LabelMapping.load()
    t0 = time.time()
    if a.reuse_arrays:
        z = np.load(out / "arrays.npz"); arr = {k: z[k] for k in z.files}
        finfo = pd.read_csv(out / "files.csv"); fines = json.loads((out / "fines.json").read_text())
    else:
        manifest = pd.read_csv(a.manifest); pinned = json.loads(Path(a.source_sha256).read_text())
        arr, finfo, fines = scan(root, F, mapping, manifest, pinned, a.manifest_prefix)
        np.savez(out / "arrays.npz", **arr); finfo.to_csv(out / "files.csv", index=False)
        (out / "fines.json").write_text(json.dumps(fines))
    res, fpr, fpv, rp, pf, top = analyse(arr, finfo, fines, list(mapping.families), F, root)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "overlap_audit.json").write_text(json.dumps(res, indent=1))
    fpr.to_csv(out / "family_pair_rows.csv"); fpv.to_csv(out / "family_pair_vectors.csv"); rp.to_csv(out / "role_pair_rows.csv")
    pf.to_csv(out / "per_fine_label.csv", index=False); top.to_csv(out / "top_ddos_dos_vectors.csv", index=False)
    print(json.dumps({k: res[k] for k in ("rows", "distinct_vectors", "ddos_dos", "cross_partition")}, indent=1))


if __name__ == "__main__":
    main()
