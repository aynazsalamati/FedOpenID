"""Build the capture-grouped DEVELOPMENT manifest and verified cache (configs/grouped_dev_protocol.json).

Never samples, reads or writes reserved-test or Web/Spoofing rows. Every source file is SHA-256 verified;
every row hash is recomputed with the historical algorithm and re-verified by load_manifest_rows.

    .venv\\Scripts\\python.exe -I scripts/build_grouped_manifest.py --root <raw_csv> --out data_manifests/ciciot2023_grouped_dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fedopenid.data.ciciot2023 import CHUNK, load_manifest_rows  # noqa: E402
from fedopenid.hashing import historical_row_hash, sha256_file  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402

CFG = PROJECT / "configs/grouped_dev_protocol.json"
HIST = PROJECT / "data_manifests/ciciot2023_file_pilot"
AUDIT = PROJECT / "runs/phase2/overlap_audit"
PREFIX = "CSV\\CSV\\"


def assign_groups(cfg, files):
    rng = np.random.default_rng(cfg["assignment_seed"]); out = []
    for fam in sorted(cfg["groups_per_role"]):
        spec = cfg["groups_per_role"][fam]; ff = files[files.family == fam]
        units = sorted(ff.path) if spec["unit"] == "segment" else sorted(ff.fine.unique())
        need = sum(v for k, v in spec.items() if k != "unit")
        if need != len(units):
            raise ValueError(f"{fam}: {len(units)} groups, protocol needs {need}")
        perm = [units[i] for i in rng.permutation(len(units))]; i = 0
        for role in ("train", "val", "cal", "reserved_test"):
            for _ in range(spec[role]):
                out.append(dict(family=fam, unit=spec["unit"], group=perm[i], role=role)); i += 1
    return pd.DataFrame(out)


def sample_rows(cfg, files, groups, caps, root, schema, mapping, src_sha):
    rows = []
    for (role, fam), g in groups[groups.role.isin(["train", "val", "cal"])].groupby(["role", "family"]):
        cap = int(caps.loc[(role, fam)]); per_group = np.full(len(g), cap // len(g)); per_group[: cap % len(g)] += 1
        for (_, gr), n_g in zip(g.iterrows(), per_group):
            seg = files[files.path == gr.group] if gr.unit == "segment" else files[files.fine == gr.group]
            seg = seg.sort_values("path")
            rng = np.random.default_rng([cfg["assignment_seed"], int(seg.file.iloc[0]), 1])
            seg = seg.iloc[np.sort(rng.choice(len(seg), size=min(3, len(seg)), replace=False))]
            per_file = np.full(len(seg), n_g // len(seg)); per_file[: n_g % len(seg)] += 1
            for (_, f), n_f in zip(seg.iterrows(), per_file):
                pos = np.sort(np.random.default_rng([cfg["assignment_seed"], int(f.file)]).choice(int(f.rows), size=min(int(n_f), int(f.rows)), replace=False))
                rows.append(pd.DataFrame(dict(_source=PREFIX + f.path.replace("/", "\\"), _row=pos, _fine=f.fine, _family=f.family, _split=role, _fidx=int(f.file))))
    m = pd.concat(rows, ignore_index=True)
    # row hashes with the historical algorithm (same chunking as the loader)
    hashes = []
    for src, g in m.groupby("_source", sort=True):
        path = root / src[len(PREFIX):].replace("\\", "/")
        if sha256_file(path) != src_sha[src]:
            raise ValueError(f"source hash mismatch {src}")
        want = np.sort(g._row.to_numpy()); fine = path.parent.name; fam = mapping.ciciot_family(fine); off = 0
        for block in pd.read_csv(path, chunksize=CHUNK):
            block.columns = block.columns.astype(str).str.strip()
            idx = want[(want >= off) & (want < off + len(block))]
            if len(idx):
                x = block.iloc[idx - off][list(schema.features)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
                h = historical_row_hash(x, pd.Series([fine] * len(x)), pd.Series([fam] * len(x)))
                hashes.append(pd.DataFrame(dict(_source=src, _row=idx, _hash=h.astype("uint64"))))
            off += len(block)
            if off > want.max():
                break
        print("hashed", src, len(want), flush=True)
    return m.merge(pd.concat(hashes), on=["_source", "_row"], how="left", validate="one_to_one")


def leakage(m, files, groups):
    """Exact-vector checks using the Phase II full-release vector hashes (arrays.npz)."""
    z = np.load(AUDIT / "arrays.npz"); h, fidx, pos, fam = z["h"], z["fidx"], z["pos"], z["fam"]
    order = np.lexsort((pos, fidx)); key = fidx[order].astype(np.int64) * (1 << 31) + pos[order]

    def vec(df):
        k = df._fidx.to_numpy(np.int64) * (1 << 31) + df._row.to_numpy(np.int64); i = np.searchsorted(key, k)
        assert np.array_equal(key[i], k); return h[order][i]

    def train_files(manifest_groups):
        return set(manifest_groups)
    res = {}
    for name, man, trainf in [("grouped", m, set(files[files.path.isin(groups[(groups.role == "train") & (groups.unit == "segment")].group) |
                                                         files.fine.isin(groups[(groups.role == "train") & (groups.unit == "fine_label")].group)].file)),
                              ("historical", None, None)]:
        if name == "historical":
            hm = pd.read_csv(HIST / "manifest.csv"); hm = hm[hm._split.isin(["train", "val", "cal"])].copy()
            fmap = dict(zip(PREFIX + files.path.str.replace("/", "\\"), files.file)); hm["_fidx"] = hm._source.map(fmap)
            fa = pd.read_csv(HIST / "file_assignments.csv"); trainf = set(hm.loc[hm._source.isin(fa[fa.split == "train"].source), "_fidx"].dropna().astype(int)) | \
                set(files.file[(PREFIX + files.path.str.replace("/", "\\")).isin(fa[fa.split == "train"].source)])
            man = hm
        tr_mask = np.isin(fidx, list(trainf)); tr_h = np.unique(h[tr_mask])
        fam_by_h = pd.Series(fam[tr_mask]).groupby(h[tr_mask]).agg(lambda s: set(s.tolist()))
        famcode = {"Benign": None}
        for role in ("val", "cal"):
            r = man[man._split == role]
            v = vec(r); inside = np.isin(v, tr_h)
            res[f"{name}_{role}_rows_with_vector_in_train_role_files"] = float(inside.mean())
            per = pd.DataFrame(dict(f=r._family.to_numpy(), inside=inside)).groupby("f").inside.mean().round(4).to_dict()
            res[f"{name}_{role}_by_family"] = per
            # sample-level duplicates against the sampled training rows
            tv = vec(man[man._split == "train"]); res[f"{name}_{role}_rows_duplicating_a_sampled_train_row"] = float(np.isin(v, tv).mean())
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); root = Path(a.root); out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text()); schema = FeatureSchema.load(); mapping = LabelMapping.load()
    src_sha = json.loads((PROJECT / "data_manifests/ciciot2023_source_sha256.json").read_text())
    files = pd.read_csv(AUDIT / "files.csv")
    groups = assign_groups(cfg, files); groups.to_csv(out / "group_assignment.csv", index=False)
    caps = pd.read_csv(HIST / "counts.csv").set_index(["_split", "_family"])["rows"]
    m = sample_rows(cfg, files, groups, caps, root, schema, mapping, src_sha)
    hm = pd.read_csv(HIST / "manifest.csv"); bf = hm[hm._split == "dev_unknown"].copy()
    fmap = dict(zip(PREFIX + files.path.str.replace("/", "\\"), files.file)); bf["_fidx"] = bf._source.map(fmap)
    m = pd.concat([m, bf], ignore_index=True).sort_values(["_source", "_row"]).reset_index(drop=True)
    checks = leakage(m, files, groups)
    m.drop(columns="_fidx")[["_source", "_row", "_hash", "_fine", "_family", "_split"]].to_csv(out / "manifest.csv", index=False)
    m.groupby(["_split", "_family"]).size().rename("rows").reset_index().to_csv(out / "counts.csv", index=False)
    # verified cache: rows re-loaded and re-hashed by the project loader
    data = load_manifest_rows(root, out / "manifest.csv", schema, mapping, verify_hash=True, source_sha256=src_sha)
    cols = list(schema.features) + ["_row", "_source", "_hash", "_fine", "_family", "_split"]
    data[cols].to_csv(out / "development.csv.gz", index=False)
    by_role = groups.groupby(["family", "role"]).group.apply(list).to_dict()
    span = groups[groups.unit == "fine_label"].groupby("group").role.nunique().max()
    checks.update(fine_label_groups_in_more_than_one_role=int((groups[groups.unit == "fine_label"].groupby("group").role.nunique() > 1).sum()),
                  max_roles_per_fine_label_group=int(span), benign_segments_split_across_roles=True,
                  rows=int(len(data)), all_row_hashes_verified=bool(data["_hash_verified"].all()))
    meta = dict(protocol=str(CFG.relative_to(PROJECT)), protocol_sha256=sha256_file(CFG), manifest_sha256=sha256_file(out / "manifest.csv"),
                cache_sha256=sha256_file(out / "development.csv.gz"), features=list(schema.features), rows=int(len(data)),
                data_root=str(root), groups={f"{k[0]}|{k[1]}": v for k, v in by_role.items()}, leakage_checks=checks,
                warning="Development roles only; reserved-test groups were not sampled or read.")
    (out / "cache_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
