"""Phase IX (amendment A1): build the IoT-PRISM CICIoT2023 execution cache, the CICIoT2023 rehearsal stand-in sets,
the two CIC IIoT 2025 test-sample manifests (metadata only), and the DoS/DDoS-semantics and role-boundary leakage audits.

CIC IIoT 2025: only record_id, capture, piece, label_behaviour, split and the ground-truth column n_attackers_10s are read.
No CIC IIoT 2025 feature value is read here. Refuses to overwrite an existing cache.
Usage: .venv/Scripts/python -I scripts/phase9_prepare.py <repo_root> [--workers 6]
"""
import glob, gzip, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

R = os.path.abspath(sys.argv[1]); W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
P = os.path.join(R, "data/external/IoT-PRISM_v1.3"); C23 = os.path.join(P, "x_ciciot2023/ciciot2023")
CACHE = os.path.join(R, "data_manifests/phase9_prism_cache"); MAN = os.path.join(R, "data_manifests/phase9")
RUN = os.path.join(R, "runs/phase9"); AUD = os.path.join(RUN, "audit")
K = ["Benign", "DDoS", "DoS", "Mirai", "Recon"]; BUFFER_S = 11.0   # 10-s context windows + the 1-s slice
ASSIGN_SEED, TEST_SEED, PER_CLASS = 2027, 9000, 20000
CONCORDANT_SHA = "50b062b880838b4c977d6775b669523847ad6dee2695c18e9ef2c335ba3816f4"
FC = json.load(open(os.path.join(P, "features_v13.json")))["columns"]
FEATS = [f for f in json.load(open(os.path.join(R, "runs/phase9_f1/features_frozen.json")))
         if "lookahead_1s" not in FC[f].get("tags", [])]                    # amendment A1.3: 105 features
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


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
    return None


def capfam25(c):
    for p, f in (("Benign", "Benign"), ("DDOS-", "DDoS"), ("DOS-", "DoS"), ("MALWARE-MIRAI-", "Mirai"), ("RECON-", "Recon")):
        if c.startswith(p): return f
    return None


def natt(s):
    s = pd.to_numeric(s, errors="coerce")
    return np.select([s >= 2, s == 1], ["2+", "1"], "0/NA")


def waterfill(a, T):
    """Equal integer quota over sorted keys (remainder to the first keys); short keys give all, shortfall re-split."""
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


def pass1(f):
    d = pd.read_csv(f, usecols=["record_id", "capture", "piece", "label_behaviour", "split", "chain_age_s", "n_attackers_10s"])
    d["n"] = d.record_id.str.rsplit("#", n=1).str[1].astype(np.int64)
    d["fam"] = d.label_behaviour.map(fam23); d["natt"] = natt(d.n_attackers_10s)
    d["spill"] = d.piece != os.path.basename(f).split("__")[1].split(".flows")[0]   # record stored in another recording's file
    return d.drop(columns=["record_id", "n_attackers_10s"]).astype({"capture": "category", "piece": "category", "label_behaviour": "category", "split": "category"}), f


def pass2(args):
    f, want = args
    d = pd.read_csv(f, usecols=["record_id"] + FEATS)
    return d[d.record_id.isin(want)]


def iiot_gt(f):
    d = pd.read_csv(f, usecols=["capture", "label_behaviour", "split", "n_attackers_10s"])
    d = d[(d.split != "gap") & d.label_behaviour.str.match("DOS-|DDOS-")]
    return pd.crosstab([d.label_behaviour.str.split("-").str[0], d.capture.map(capfam25)], natt(d.n_attackers_10s))


def main():
    if os.path.exists(os.path.join(CACHE, "cache_metadata.json")):
        raise SystemExit("cache exists; refusing to overwrite")
    for d in (CACHE, MAN, AUD):
        os.makedirs(d, exist_ok=True)
    mp = pd.read_csv(os.path.join(R, "runs/phase9_f1/ciciot2023_role_mapping.csv"))
    use = mp[mp.role != "reserved_test"]
    reserved = mp[mp.role == "reserved_test"]
    res_pieces = set(reserved.loc[reserved.prism_piece != "*", "prism_piece"])
    res_caps = set(reserved.loc[reserved.prism_piece == "*", "prism_capture"])
    files = sorted(f for f in glob.glob(os.path.join(C23, "parts/*.flows*.csv.gz"))
                   if os.path.basename(f).split("__")[0] in set(use.prism_capture)
                   and os.path.basename(f).split("__")[0] not in res_caps
                   and os.path.basename(f).split("__")[1].split(".flows")[0] not in res_pieces)
    mcache = os.path.join(AUD, "pass1_meta.pkl")   # identifiers/labels only; reused if the run is repeated
    if os.path.exists(mcache):
        meta = pd.read_pickle(mcache)
    else:
        with ProcessPoolExecutor(W) as ex:
            meta = pd.concat([d for d, _ in ex.map(pass1, files)], ignore_index=True)
        for c in ("capture", "piece", "label_behaviour", "split"):
            meta[c] = meta[c].astype(str)
        meta.to_pickle(mcache, protocol=5)
    spill = meta[meta.spill].groupby(["capture", "piece"]).size()
    meta = meta[~meta.spill].drop(columns="spill")   # A1.5: records carried across a recording boundary are never used
    bad = (meta.piece.isin(res_pieces) & meta.capture.eq("Benign_Final")) | meta.capture.isin(res_caps)
    assert not bad.any(), ("reserved data read", meta[bad].groupby(["capture", "piece"]).size())
    # role of each record = role of its frozen group (Benign by segment)
    role = {}
    for r in use.itertuples():
        role[(r.prism_capture, r.prism_piece)] = (r.role, r.family, r.frozen_group)
    key = [(c, p) if (c, p) in role else (c, "*") for c, p in zip(meta.capture, meta.piece)]
    meta["role"], meta["gfam"], meta["group"] = zip(*[role[k] for k in key])
    meta["rel_t"] = meta.chain_age_s - meta.groupby("piece").chain_age_s.transform("min")
    piece_start = meta.groupby(["role", "piece"]).chain_age_s.min().reset_index()

    # --- audits ------------------------------------------------------------------------------------------------
    sf = pd.read_csv(os.path.join(C23, "sampling_frame.csv"))
    sf["role"] = [role.get((c, p), role.get((c, "*"), ("unused/reserved",)))[0] for c, p in zip(sf.capture, sf.piece)]
    chains = sf.groupby("chain_id").role.agg(lambda s: sorted(set(s)))
    nonfirst = piece_start[piece_start.chain_age_s > 0]
    leak = dict(chains=int(len(chains)), chains_spanning_roles=int(sum(len(v) > 1 for v in chains)),
                recordings_read=int(meta.piece.nunique()), recordings_starting_mid_chain=int(len(nonfirst)),
                buffer_s=BUFFER_S, kept_feature_max_window_s=int(max(FC[f].get("window_s", 0) for f in FEATS)),
                records_in_buffer=meta[meta.rel_t < BUFFER_S].groupby("role").size().to_dict(),
                records_stored_in_another_recordings_file=spill.reset_index(name="n").to_dict("records"),
                note_reserved="the 11,162-type spill-over rows of a reserved segment, if listed above, were read for identifiers/labels only (no feature values) and are excluded",
                reasoning="IoT-PRISM carries extractor state along a chain; chains run across captures of different roles. "
                          "chain_drift and history_dependent features are excluded; the kept features look back at most 10 s "
                          "(lookahead features removed), so only records in the first 10 s of a recording can contain traffic "
                          "of the preceding recording. Those records (first 11 s of every recording) are excluded from every "
                          "CICIoT2023 role and from the rehearsal sets.")
    json.dump(leak, open(os.path.join(AUD, "role_boundary_leakage.json"), "w"), indent=1, default=int)
    dd = meta[meta.fam.isin(["DDoS", "DoS"]) & (meta.split != "gap")]
    sem23 = pd.crosstab([dd.fam, dd.gfam.rename("capture_family")], dd.natt)
    with ProcessPoolExecutor(min(W, 7)) as ex:
        fs25 = sorted(f for f in glob.glob(os.path.join(P, "x_iiot2025/iiot2025/iiot2025_v13_part0*.csv.gz")))
        sem25 = pd.concat(list(ex.map(iiot_gt, fs25))).fillna(0).groupby(level=[0, 1]).sum().astype(int)
    sem25.index = sem25.index.set_names(["label_family", "capture_family"])
    sem = pd.concat({"ciciot2023": sem23.rename_axis(["label_family", "capture_family"]), "iiot2025": sem25})
    sem.to_csv(os.path.join(AUD, "dos_ddos_semantics.csv"))

    # --- training cache (frozen grouped rule; A1.5 buffer; water-fill within a group) -------------------------------
    elig = meta[(meta.split != "gap") & (meta.rel_t >= BUFFER_S) & (meta.fam == meta.gfam)]
    pieces_all = sorted(meta.piece.unique()); pidx = {p: i for i, p in enumerate(pieces_all)}
    caps = pd.read_csv(os.path.join(R, "data_manifests/ciciot2023_grouped_dev/counts.csv")).set_index(["_split", "_family"]).rows
    ga = pd.read_csv(os.path.join(R, "data_manifests/ciciot2023_grouped_dev/group_assignment.csv"))
    ga = ga[ga.role.isin(["train", "val", "cal"])]
    sel = []
    plan_groups = [(rf, g) for rf, g in ga.groupby(["role", "family"], sort=True)] + [(("dev_unknown", "BruteForce"), None)]
    for (rl, fm), g in plan_groups:
        cap = int(caps.loc[(rl, fm)]); groups = list(g.group) if g is not None else ["DictionaryBruteForce"]
        per = np.full(len(groups), cap // len(groups)); per[: cap % len(groups)] += 1
        for grp, n_g in zip(groups, per):
            e = elig[(elig.group == grp) & (elig.role == rl)]
            cnt = e.groupby("piece").size().sort_index()
            ch = np.random.default_rng([ASSIGN_SEED, pidx[cnt.index[0]], 1]).choice(len(cnt), min(3, len(cnt)), replace=False)
            chosen = cnt.iloc[np.sort(ch)]
            q = waterfill(chosen.to_dict(), int(n_g))
            if sum(q.values()) < n_g:
                q = waterfill(cnt.to_dict(), int(n_g))
            assert sum(q.values()) == n_g, (grp, n_g)
            for p, n_p in q.items():
                ids = np.sort(e.loc[e.piece == p, "n"].to_numpy())
                pick = np.sort(ids[np.random.default_rng([ASSIGN_SEED, pidx[p]]).choice(len(ids), n_p, replace=False)])
                cap_name = e.capture.iloc[0]
                sel.append(pd.DataFrame(dict(_source=f"{cap_name}/{p}", _row=pick, _fine=cap_name, _family=fm, _split=rl)))
    tr = pd.concat(sel, ignore_index=True)

    # --- rehearsal stand-in sets: CICIoT2023 validation-role recordings, cache rows removed ----------------------
    v = meta[(meta.role == "val") & (meta.split != "gap") & (meta.rel_t >= BUFFER_S) & meta.fam.isin(K)].copy()
    v["_source"] = v.capture + "/" + v.piece
    v = v[~pd.MultiIndex.from_arrays([v._source, v.n]).isin(pd.MultiIndex.from_arrays([tr._source, tr._row]))]
    v["unit"] = np.where(v.capture == "Benign_Final", v._source, v.capture)
    reh = {}
    for name, frame in (("primary_behaviour", v), ("sens_concordant", v[v.fam == v.gfam])):
        units = sorted(frame.unit.unique()); out = []
        for f in K:
            fr = frame[frame.fam == f]
            q = waterfill(fr.groupby("unit").size().to_dict(), PER_CLASS)
            for u, n_u in q.items():
                ids = fr[fr.unit == u][["_source", "n"]].sort_values(["_source", "n"])
                pick = np.random.default_rng([TEST_SEED, units.index(u), K.index(f)]).choice(len(ids), n_u, replace=False)
                out.append(ids.iloc[np.sort(pick)].assign(fam=f, unit=u, unit_family=fr[fr.unit == u].gfam.iloc[0]))
        reh[name] = pd.concat(out, ignore_index=True)

    # --- pass 2: feature values (CICIoT2023 only) --------------------------------------------------------------
    need = pd.concat([tr[["_source", "_row"]]] + [r[["_source", "n"]].rename(columns={"n": "_row"}) for r in reh.values()]).drop_duplicates()
    need["record_id"] = need._source + "#" + need._row.astype(str)
    byfile = {}
    for f in files:
        cap, rest = os.path.basename(f).split("__"); src = f"{cap}/{rest.split('.flows')[0]}"
        ids = set(need.record_id[need._source == src])
        if ids:
            byfile[f] = ids
    with ProcessPoolExecutor(W) as ex:
        X = pd.concat(ex.map(pass2, list(byfile.items())), ignore_index=True)
    assert X.record_id.is_unique and len(X) == len(need), (len(X), len(need))
    X = X.set_index("record_id")
    tr["record_id"] = tr._source + "#" + tr._row.astype(str)
    cache = pd.concat([X.loc[tr.record_id, FEATS].reset_index(drop=True).astype("float64"), tr.reset_index(drop=True)], axis=1)
    cache["_hash"] = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in cache.record_id]
    cache["_hash"] = cache["_hash"].astype("uint64")
    cache = cache.drop(columns="record_id").sort_values(["_split", "_source", "_row"], kind="stable").reset_index(drop=True)
    cache["_order"] = range(len(cache))

    # A1 constant-feature rule: decided on train-role rows only
    trv = cache[cache._split == "train"][FEATS].replace([np.inf, -np.inf], np.nan)
    const = [f for f in FEATS if trv[f].nunique(dropna=True) <= 1]
    feats = [f for f in FEATS if f not in const]
    schema = dict(schema_id="phase9_prism_v13_primary", status="frozen (Phase IX amendment A1)", features=feats, n_features=len(feats),
                  dropped_constant_on_train=const, source="IoT-PRISM v1.3 features_v13.json",
                  forbidden_inputs=["label", "label_behaviour", "label_capture", "label_rule", "record_id", "capture", "piece", "split",
                                    "sample_weight", "chain_id", "chain_age_s", "_source", "_row", "_hash", "_fine", "_family", "_split", "_client"],
                  missing_policy="inf -> NaN -> training median (engine preprocessor)")
    json.dump(schema, open(os.path.join(R, "configs/feature_schema_phase9_prism.json"), "w"), indent=1)

    manifest = cache[["_source", "_row", "_hash", "_fine", "_family", "_split"]]
    manifest.to_csv(os.path.join(CACHE, "manifest.csv"), index=False, lineterminator="\n")
    cache.to_pickle(os.path.join(CACHE, "known_roles.pkl"), protocol=5)
    pd.testing.assert_frame_equal(pd.read_pickle(os.path.join(CACHE, "known_roles.pkl")), cache, check_exact=True)
    cm = dict(manifest="data_manifests/phase9_prism_cache/manifest.csv", manifest_sha256=sha(os.path.join(CACHE, "manifest.csv")),
              rows=len(cache), rows_by_role=cache._split.value_counts().to_dict(),
              rows_by_role_family=cache.groupby(["_split", "_family"]).size().rename("n").reset_index().to_dict("records"),
              files={"known_roles.pkl": sha(os.path.join(CACHE, "known_roles.pkl"))}, buffer_s=BUFFER_S,
              builder="scripts/phase9_prepare.py", source="IoT-PRISM v1.3 ciciot2023 flow records")
    json.dump(cm, open(os.path.join(CACHE, "cache_metadata.json"), "w"), indent=1, default=int)

    for name, r in reh.items():
        r = r.assign(record_id=r._source + "#" + r.n.astype(str))
        fr = pd.concat([X.loc[r.record_id, FEATS].reset_index(drop=True), r[["record_id", "fam", "unit", "unit_family"]].reset_index(drop=True)], axis=1)
        fr.to_pickle(os.path.join(RUN, f"rehearsal_eval_{name}.pkl"), protocol=5)

    # --- CIC IIoT 2025 test-sample manifests (metadata only) -----------------------------------------------------
    m = pd.read_pickle(os.path.join(R, "runs/phase9_f1/iiot2025_meta.pkl"))
    m = m[m.split != "gap"].assign(fam=lambda d: d.label_behaviour.map(fam25), cfam=lambda d: d.capture.map(capfam25))
    out_h = {}
    for name, frame in (("sens_concordant", m[m.fam.notna() & (m.fam == m.cfam)]), ("primary_behaviour", m[m.fam.notna()])):
        caps_sorted = sorted(frame.capture.unique()); parts = []
        for f in K:
            fr = frame[frame.fam == f]
            q = waterfill(fr.groupby("capture").size().to_dict(), PER_CLASS)
            for c, n_c in q.items():
                ids = np.sort(fr.loc[fr.capture == c, "record_id"].to_numpy())
                rs = [TEST_SEED, caps_sorted.index(c)] if name == "sens_concordant" else [TEST_SEED, caps_sorted.index(c), K.index(f)]
                pick = np.random.default_rng(rs).choice(len(ids), n_c, replace=False)
                parts.append(pd.DataFrame({"capture": c, "record_id": np.sort(ids[pick]), "fam": f}))
        s = pd.concat(parts)
        if name == "sens_concordant":   # must reproduce the F1 sample exactly (same ordering as phase9_f1_audit.py)
            s = s.sort_values("capture", kind="stable")
        buf = s[["capture", "record_id", "fam"]].to_csv(index=False, lineterminator="\n").encode()
        out_h[name] = dict(records=len(s), content_sha256=hashlib.sha256(buf).hexdigest(),
                           per_class=s.fam.value_counts().to_dict(), captures_per_class=s.groupby("fam").capture.nunique().to_dict())
        with gzip.GzipFile(os.path.join(MAN, f"iiot2025_test_sample_{name}.csv.gz"), "wb", mtime=0) as g:
            g.write(buf)
        out_h[name]["file_sha256"] = sha(os.path.join(MAN, f"iiot2025_test_sample_{name}.csv.gz"))
    assert out_h["sens_concordant"]["content_sha256"] == CONCORDANT_SHA, "concordant sample differs from the F1 sample"
    rep = dict(features_n=len(feats), dropped_constant=const, cache=cm, leakage=leak, test_samples=out_h,
               rehearsal_sets={k: dict(records=len(r), per_class=r.fam.value_counts().to_dict(), units=int(r.unit.nunique())) for k, r in reh.items()},
               dos_ddos_semantics=sem.reset_index().to_dict("records"))
    json.dump(rep, open(os.path.join(AUD, "prepare_report.json"), "w"), indent=1, default=int)
    print(json.dumps(rep, indent=1, default=int)[:6000])


if __name__ == "__main__":
    main()
