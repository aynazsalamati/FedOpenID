"""Phase IX F1: metadata-only audit of IoT-PRISM v1.3 and freeze of PHASE9_PLAN.json.

Reads only identifiers, labels, splits and checksums. No model is applied, no feature value
of CIC IIoT 2025 is read, and no outcome is computed.
Usage: .venv/Scripts/python -I scripts/phase9_f1_audit.py <repo_root>
"""
import glob, gzip, hashlib, io, json, os, sys
import numpy as np, pandas as pd

R = sys.argv[1]
P = os.path.join(R, "data/external/IoT-PRISM_v1.3")
OUT = os.path.join(R, "runs/phase9_f1")
os.makedirs(OUT, exist_ok=True)
TEST_SEED = 9000          # fixed before any Phase IX model exists; never changed
TEST_PER_CLASS = 20000
K = ["Benign", "DDoS", "DoS", "Mirai", "Recon"]


def sha(path, b=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (c := f.read(b)):
            h.update(c)
    return h.hexdigest()


# 1. Provenance and checksums --------------------------------------------------------------
sums = dict(l.split()[::-1] for l in open(os.path.join(P, "SHA256SUMS")) if l.strip())
files = {}
for f in ["features_v13.json", "README.md", "ciciot2023_v13.zip", "iiot2025_v13.zip",
          "iiot2025_v13_sampling_frame.zip", "iiot2025_v13_dropped.zip"]:
    s = sha(os.path.join(P, f))
    files[f] = {"sha256": s, "bytes": os.path.getsize(os.path.join(P, f)), "matches_SHA256SUMS": s == sums.get(f)}
assert all(v["matches_SHA256SUMS"] for v in files.values()), files
inner = {}
for d in ["x_ciciot2023/ciciot2023", "x_iiot2025/iiot2025"]:
    ok = bad = skipped = 0
    for l in open(os.path.join(P, d, "SHA256SUMS")):
        h, n = l.split(maxsplit=1); n = n.strip().lstrip("*")
        fp = os.path.join(P, d, n)
        if not os.path.exists(fp):
            skipped += 1; continue          # dropped/* records were not extracted (not used)
        ok, bad = (ok + 1, bad) if sha(fp) == h else (ok, bad + 1)
    inner[d] = {"ok": ok, "failed": bad, "not_extracted": skipped}
    assert bad == 0

# 2. Feature schema -------------------------------------------------------------------------
J = json.load(open(os.path.join(P, "features_v13.json")))
EX_TAGS = {"chain_drift", "tool_constant", "history_dependent", "snaplen_sensitive",
           "superframe_sensitive", "offset_sensitive", "l2_sensor"}
feats = [n for n, m in J["columns"].items() if m.get("role") == "feature"
         and not EX_TAGS & set(m.get("tags", [])) and m.get("group") != "sender_fingerprint"]
roles = pd.Series({n: m.get("role") for n, m in J["columns"].items()}).value_counts().to_dict()
hdr_i = pd.read_csv(sorted(glob.glob(os.path.join(P, "x_iiot2025/iiot2025/iiot2025_v13_part0*.csv.gz")))[0], nrows=0).columns
hdr_c = pd.read_csv(sorted(glob.glob(os.path.join(P, "x_ciciot2023/ciciot2023/parts/*.flows*.csv.gz")))[0], nrows=0).columns
assert all(f in hdr_i and f in hdr_c for f in feats)
lookahead = [f for f in feats if "lookahead_1s" in J["columns"][f].get("tags", [])]
feat_hash = hashlib.sha256("\n".join(feats).encode()).hexdigest()
json.dump(feats, open(os.path.join(OUT, "features_frozen.json"), "w"), indent=0)


# 3. Label maps (identical rule on both sides) ----------------------------------------------
def fam23(l):
    l = l.upper()
    if l == "BENIGN": return "Benign"
    if l.startswith("DDOS-"): return "DDoS"
    if l.startswith("DOS-"): return "DoS"
    if l.startswith("MIRAI-"): return "Mirai"
    if l.startswith("RECON-") or l == "VULNERABILITYSCAN": return "Recon"
    if l == "DICTIONARYBRUTEFORCE": return "BruteForce"
    return None


def fam25(l):
    if l == "BENIGN": return "Benign"
    if l.startswith("DDOS-"): return "DDoS"
    if l.startswith("DOS-"): return "DoS"
    if l in ("MALWARE-MIRAI-SYN-FLOOD", "MALWARE-MIRAI-UDP-FLOOD"): return "Mirai"
    if l.startswith("RECON-"): return "Recon"
    return None                      # MIRAI-PROPAGATION, brute force, web, MITM: excluded


def capfam25(c):
    for p, f in (("Benign", "Benign"), ("DDOS-", "DDoS"), ("DOS-", "DoS"),
                 ("MALWARE-MIRAI-", "Mirai"), ("RECON-", "Recon")):
        if c.startswith(p): return f
    return None


# 4. CICIoT2023: frozen roles -> PRISM captures/pieces ---------------------------------------
ga = pd.read_csv(os.path.join(R, "data_manifests/ciciot2023_grouped_dev/group_assignment.csv"))
sf23 = pd.read_csv(os.path.join(P, "x_ciciot2023/ciciot2023/sampling_frame.csv"))
sf23 = sf23[sf23.split != "gap"].assign(fam=lambda d: d.label_behaviour.map(fam23))
caps23 = {c.upper(): c for c in sf23.capture.unique()}
rows = []
for g in ga.itertuples():
    if g.unit == "segment":
        cap, piece = g.group.split("/")[0], g.group.split("/")[1].replace(".pcap.csv", ".pcap")
        sub = sf23[(sf23.capture == cap) & (sf23.piece == piece)]
    else:
        cap, piece = caps23[g.group.upper()], "*"
        sub = sf23[sf23.capture == cap]
    m = sub[sub.fam == g.family]
    rows.append(dict(family=g.family, frozen_group=g.group, role=g.role, prism_capture=cap, prism_piece=piece,
                     pieces=sub.piece.nunique(), eligible_records=int(m.kept.sum()),
                     other_label_records=int(sub[sub.fam != g.family].kept.sum())))
mp = pd.DataFrame(rows)
bf = sf23[(sf23.capture == "DictionaryBruteForce") & (sf23.fam == "BruteForce")]
mp.loc[len(mp)] = dict(family="BruteForce", frozen_group="DictionaryBruteForce", role="dev_unknown",
                       prism_capture="DictionaryBruteForce", prism_piece="*", pieces=bf.piece.nunique(),
                       eligible_records=int(bf.kept.sum()), other_label_records=None)
assert (mp.eligible_records > 0).all() and len(mp) == len(ga) + 1
cnt = pd.read_csv(os.path.join(R, "data_manifests/ciciot2023_grouped_dev/counts.csv"))
feas = mp.groupby(["role", "family"]).eligible_records.sum().reset_index().merge(
    cnt.rename(columns={"_split": "role", "_family": "family", "rows": "frozen_cap"}), how="left")
feas["feasible"] = feas.eligible_records >= feas.frozen_cap.fillna(0)
mp.to_csv(os.path.join(OUT, "ciciot2023_role_mapping.csv"), index=False)
feas.to_csv(os.path.join(OUT, "ciciot2023_role_feasibility.csv"), index=False)

# 5. CIC IIoT 2025: availability, independence checks, frozen test sample --------------------
meta = pd.read_pickle(os.path.join(OUT, "iiot2025_meta.pkl"))
assert meta.record_id.is_unique
meta = meta[meta.split != "gap"].assign(fam=lambda d: d.label_behaviour.map(fam25),
                                         cfam=lambda d: d.capture.map(capfam25))
el = meta[meta.fam.notna() & (meta.fam == meta.cfam)]
piece_caps = meta.groupby("piece").capture.nunique()
avail = el.groupby(["fam", "capture"]).size().rename("available").reset_index()


def waterfill(a, T):
    a = dict(sorted(a.items())); q = {}
    while a:
        n, rem = len(a), T - sum(q.values())
        base = {c: rem // n + (1 if i < rem % n else 0) for i, c in enumerate(a)}
        sat = [c for c in a if a[c] <= base[c]]
        if not sat:
            q.update(base); break
        for c in sat:
            q[c] = a.pop(c)
    return q


quota = {}
for f in K:
    quota.update(waterfill(dict(avail[avail.fam == f][["capture", "available"]].values), TEST_PER_CLASS))
avail["quota"] = avail.capture.map(quota)
avail.to_csv(os.path.join(OUT, "iiot2025_availability_quota.csv"), index=False)
caps_sorted = sorted(avail.capture)
parts = []
for j, c in enumerate(caps_sorted):
    ids = np.sort(el.loc[el.capture == c, "record_id"].to_numpy())
    pick = np.random.default_rng([TEST_SEED, j]).choice(len(ids), quota[c], replace=False)
    parts.append(pd.DataFrame({"capture": c, "record_id": np.sort(ids[pick])}))
samp = pd.concat(parts).merge(el[["record_id", "fam"]], on="record_id")
buf = samp[["capture", "record_id", "fam"]].to_csv(index=False, lineterminator="\n").encode()
samp_hash = hashlib.sha256(buf).hexdigest()
with gzip.GzipFile(os.path.join(OUT, "iiot2025_test_sample.csv.gz"), "wb", mtime=0) as g:
    g.write(buf)

# 6. Report -----------------------------------------------------------------------------------
by = avail.groupby("fam").agg(captures=("capture", "size"), available=("available", "sum"), sampled=("quota", "sum"),
                              min_capture=("available", "min"), captures_short=("available", lambda s: 0))
for f in K:
    q = TEST_PER_CLASS / by.loc[f, "captures"]
    by.loc[f, "captures_short"] = int((avail[avail.fam == f].available < q).sum())
audit = {
    "files": files, "inner_checksums": inner,
    "column_roles": roles, "features_kept": len(feats), "features_sha256": feat_hash, "lookahead_1s_kept": lookahead,
    "iiot2025_records": int(len(meta)), "pieces_in_more_than_one_capture": int((piece_caps > 1).sum()),
    "shared_piece_names_with_ciciot2023": len(set(meta.piece) & set(sf23.piece)),
    "excluded_labels_iiot2025": meta[meta.fam.isna()].label_behaviour.value_counts().to_dict(),
    "cross_family_records_dropped_iiot2025": int((meta.fam.notna() & (meta.fam != meta.cfam)).sum()),
    "per_class": by.reset_index().to_dict("records"),
    "test_sample_records": int(len(samp)), "test_sample_sha256": samp_hash,
    "ciciot2023_roles_feasible": bool(feas.feasible.all()),
}
json.dump(audit, open(os.path.join(OUT, "f1_audit.json"), "w"), indent=1, default=int)
print(json.dumps(audit, indent=1, default=int))
