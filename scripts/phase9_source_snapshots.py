"""Historical source snapshots + version mapping for Phase V and Phase VI (read-only on git history and run records).

* Full source snapshots (`git archive`) of the execution commits. Excluded from the zips, but listed with SHA-256:
  dataset-derived rows (*.pkl, development.csv.gz, seen_holdout.csv.gz), the superseded v1.0 CICIoMT2024 cache record,
  and manuscript/ (byte-identical to the current manuscript/ in every listed commit; shipped in the manuscript package).
* Result commits are shipped as exact binary diffs against their execution commit (`git apply` reproduces the tree).
* Per-file SHA-256 manifest of every listed commit tree (including excluded files) and the frozen plan hashes.
* Every run's recorded code_files_sha256 (run_record.json) is matched file-by-file against ALL commits in history.
    .venv/Scripts/python.exe scripts/phase9_source_snapshots.py --out <dir>
"""
from __future__ import annotations
import argparse, collections, hashlib, json, subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SNAP = [("ab68498", "Phase V plan v1.2 (reserved manifest; raw-loader engine); its train_federated.py produced 72 Phase V runs"),
        ("78d26ab", "Phase V plan v1.3 execution code (SHA-pinned execution cache); Phase V lock-test reference"),
        ("20564a8", "Phase VI plan v2.0 (harmonized 26/34-feature schema; engine CSV round-trip fix)"),
        ("123bb36", "Phase VI plan v2.1 execution code (concurrent scheduling); approved external plan sha 165243ac")]
PATCH = [("78d26ab", "cb03797", "Phase V results commit"), ("123bb36", "1230c75", "Phase VI results commit")]
EXCL = [":(exclude,glob)data_manifests/**/*.pkl", ":(exclude,glob)data_manifests/**/development.csv.gz",
        ":(exclude,glob)data_manifests/**/seen_holdout.csv.gz", ":(exclude)data_manifests/exec_cache_ciciomt2024_test/cache_metadata.json",
        ":(exclude)manuscript"]
excluded = lambda p: (p.endswith(".pkl") or p.endswith("development.csv.gz") or p.endswith("seen_holdout.csv.gz")
                      or p == "data_manifests/exec_cache_ciciomt2024_test/cache_metadata.json" or p.startswith("manuscript/"))
ENGINE = lambda p: p.startswith("fedopenid/") or p.startswith("baselines/") or p == "scripts/train_federated.py"


def git(*a, binary=False):
    r = subprocess.run(["git", *a], cwd=PROJECT, capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


_h = {}
def blob(c, p):
    if (c, p) not in _h:
        r = subprocess.run(["git", "show", f"{c}:{p}"], cwd=PROJECT, capture_output=True)
        _h[(c, p)] = hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None
    return _h[(c, p)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = lambda c: dict(commit=c, full_hash=git("rev-parse", c).strip(), date=git("show", "-s", "--format=%aI", c).strip(),
                          subject=git("show", "-s", "--format=%s", c).strip(), tree=git("rev-parse", f"{c}^{{tree}}").strip())
    snaps, patches = [], []
    for c, role in SNAP + [(t, r) for _, t, r in PATCH]:
        files = git("ls-tree", "-r", "--name-only", c).splitlines(); man = [(p, blob(c, p), excluded(p)) for p in files]
        (out / f"source_{c}_FILE_SHA256.csv").write_text("path,sha256,excluded_from_zip\n" + "".join(f"{p},{h},{e}\n" for p, h, e in man))
        rec = dict(**info(c), role=role, files=len(files), excluded_from_zip=sum(m[2] for m in man),
                   manuscript_tree=git("rev-parse", f"{c}:manuscript").strip(),
                   plan_sha256={p: blob(c, p) for p in ("FINAL_CONFIRMATION_PLAN.json", "EXTERNAL_EVALUATION_PLAN.json") if blob(c, p)})
        if c in dict(SNAP):
            z = out / f"source_{c}.zip"; git("archive", "--format=zip", "-9", f"--prefix=FedOpenID_{c}/", "-o", str(z), c, "--", ".", *EXCL)
            rec.update(artifact=z.name, artifact_bytes=z.stat().st_size, artifact_sha256=hashlib.sha256(z.read_bytes()).hexdigest()); snaps.append(rec)
        else:
            base = [b for b, t, _ in PATCH if t == c][0]; pf = out / f"diff_{base}_to_{c}.patch"
            pf.write_bytes(git("diff", "--binary", "--full-index", base, c, "--", ".", *EXCL, binary=True))
            rec.update(base_snapshot=base, artifact=pf.name, artifact_bytes=pf.stat().st_size, artifact_sha256=hashlib.sha256(pf.read_bytes()).hexdigest(),
                       apply=f"unzip source_{base}.zip; cd FedOpenID_{base}; git init -q; git apply ../{pf.name}"); patches.append(rec)
    commits = git("rev-list", "--all").split()
    runmap = []
    for phase, root in (("V", "runs/confirmation/runs"), ("VI", "runs/external/runs"), ("VI_sens", "runs/external_sens/runs")):
        groups = collections.defaultdict(list)
        for rr in (PROJECT / root).glob("*/*/run_record.json"):
            r = json.loads(rr.read_text()); groups[json.dumps(r["code_files_sha256"], sort_keys=True)].append((r["code_tree_sha256"], r["started"]))
        for cfj, runs in groups.items():
            cf = json.loads(cfj); exact = [c[:7] for c in commits if all(blob(c, p) == h for p, h in cf.items())]
            per = {p: [c[:7] for c in commits if blob(c, p) == h] for p, h in cf.items()}
            base = max([s for s, _ in SNAP], key=lambda c: sum(blob(c, p) == h for p, h in cf.items()))
            diff = {p: per[p] for p, h in cf.items() if blob(base, p) != h}
            runmap.append(dict(phase=phase, code_tree_sha256=runs[0][0], n_runs=len(runs), started_first=min(s for _, s in runs), started_last=max(s for _, s in runs),
                               n_code_files=len(cf), exact_commit_match=exact, closest_snapshot=base, files_differing_from_snapshot=diff,
                               engine_files_match_snapshot=all(blob(base, p) == h for p, h in cf.items() if ENGINE(p)),
                               every_file_found_in_history=all(per[p] for p in cf)))
    rep = dict(snapshots=snaps, result_commit_patches=patches, run_code_version_map=runmap,
               notes=["Runs record SHA-256 of every code file at training time (run_record.json: code_files_sha256).",
                      "Where no single commit matches, the differing files are orchestration/verification scripts edited during execution and committed "
                      "later, or (72 Phase V runs) the pre-v1.3 train_federated.py of ab68498; each differing file is listed with the commits holding that exact version.",
                      "Exact restoration of any listed commit: `git checkout <commit>` in the repository, or unzip the snapshot and restore excluded rows per DATA_RESTORE.md."])
    (out / "VERSION_MAPPING.json").write_text(json.dumps(rep, indent=1))
    for m in runmap:
        print(m["phase"], m["n_runs"], m["exact_commit_match"][:3], m["closest_snapshot"], m["engine_files_match_snapshot"], m["every_file_found_in_history"], {k: v[:3] for k, v in m["files_differing_from_snapshot"].items()})
    print([(s["artifact"], s["artifact_bytes"]) for s in snaps + patches])


if __name__ == "__main__":
    main()
