"""Build <EXPORT_DIR>/FedOpenID_Final_Supplement.zip (read-only on the project) and verify every export ZIP hash.

    .venv/Scripts/python.exe scripts/phase9_build_supplement.py --out <EXPORT_DIR>
Contents: sources/ (historical snapshots, result-commit diffs, per-file SHA-256, VERSION_MAPPING.json), posthoc/
(runs/supplement_posthoc), docs/ (corrections, README, REPRODUCE, RESULTS, VERSIONS, DATA_RESTORE, CITATION.cff,
LICENSE_PROPOSAL, CHANGELOG, PHASE8_Q1_REVIEW), scripts/ (phase9_*), MISSING_ARTIFACTS.md (generated here).
No raw data, caches, checkpoints or per-row prediction arrays.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, subprocess, zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DOCS = ["PUBLICATION_DOCUMENTATION_CORRECTIONS.md", "README.md", "REPRODUCE.md", "RESULTS.md", "VERSIONS.md", "DATA_RESTORE.md",
        "CITATION.cff", "LICENSE_PROPOSAL.md", "CHANGELOG.md", "PHASE8_Q1_REVIEW.md", ".gitignore"]
sha = lambda b: hashlib.sha256(b).hexdigest()


def dsize(p):
    p = Path(p)
    if not p.exists():
        return None
    if p.is_file():
        return p.stat().st_size
    tot = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return tot


def missing_md(vm):
    big = {"runs/ (all run folders: checkpoints, predictions, per-row arrays)": PROJECT / "runs", "data/ (raw CICIoMT2024 CSVs)": PROJECT / "data",
           "data_manifests/ (incl. execution caches)": PROJECT / "data_manifests", "Validation package (Phase VII)": Path("<VALIDATION_PACKAGE>"),
           "Phase V run folders": PROJECT / "runs/confirmation/runs", "Phase VI primary run folders": PROJECT / "runs/external/runs",
           "Phase VI sensitivity run folders": PROJECT / "runs/external_sens/runs"}
    rows = "".join(f"| {k} | `{v}` | {dsize(v):,} |\n" if dsize(v) is not None else f"| {k} | `{v}` | **MISSING** |\n" for k, v in big.items())
    interim = sorted({p for m in vm["run_code_version_map"] for p, c in m["files_differing_from_snapshot"].items() if not c})
    n_int = sum(m["n_runs"] for m in vm["run_code_version_map"] if any(not c for c in m["files_differing_from_snapshot"].values()))
    return (
        "# Missing and excluded artifacts\n\n## Never preserved (cannot be supplied)\n\n| Artifact | Affected | Impact |\n|---|---|---|\n"
        f"| Interim uncommitted working copies of {', '.join('`'+p+'`' for p in interim)} | {n_int} Phase VI runs (training-time code record) | "
        "Orchestration/monitoring/verifier scripts only; engine files match committed versions; all 2,240 runs independently verified; re-scoring with committed code bit-identical |\n"
        "| Float64 novelty scores for Phase VI (only float32 copies saved) | 200 pipeline runs | Post-hoc ROC/PR from float32 differ from the runner's float64 AUROC by at most the value in `posthoc/posthoc_report.json`; threshold ties bounded (Phase VII §5) |\n\n"
        "## Excluded from the Telegram export (preserved on this computer)\n\n| Artifact | Exact path | Size (bytes) |\n|---|---|---|\n" + rows +
        "\nAlso excluded: tracked dataset-derived rows (`*.pkl`, `development.csv.gz`, `seen_holdout.csv.gz`; SHA-256 listed in `sources/source_*_FILE_SHA256.csv`; "
        "rebuild via `docs/DATA_RESTORE.md`), the superseded v1.0 CICIoMT2024 cache record (holds a local path), and `manuscript/` (identical in all snapshots; in the manuscript package).\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT, capture_output=True, text=True).stdout.strip():
        raise SystemExit("commit tracked changes first")
    vm = json.loads((PROJECT / "runs/supplement_sources/VERSION_MAPPING.json").read_text())
    items = [(f"sources/{f.name}", f) for f in sorted((PROJECT / "runs/supplement_sources").iterdir())]
    items += [(f"posthoc/{f.name}", f) for f in sorted((PROJECT / "runs/supplement_posthoc").iterdir())]
    items += [(f"docs/{d}", PROJECT / d) for d in DOCS] + [(f"scripts/{f.name}", f) for f in sorted((PROJECT / "scripts").glob("phase9_*.py"))]
    gen = {"MISSING_ARTIFACTS.md": missing_md(vm).encode(),
           "README_SUPPLEMENT.md": (f"# FedOpenID final supplement\n\nBuilt from commit `{head}`. Read `docs/PUBLICATION_DOCUMENTATION_CORRECTIONS.md`, "
                                    "`docs/VERSIONS.md`, `posthoc/README_POSTHOC.md`, `MISSING_ARTIFACTS.md`.\n\n- `sources/`: exact historical source snapshots "
                                    "(Phase V `ab68498`, `78d26ab`; Phase VI v2.0 `20564a8`, v2.1 `123bb36`), result-commit diffs, per-file SHA-256, run-to-version map.\n"
                                    "- `posthoc/`: POST-HOC metrics derived from saved predictions only; not confirmatory; H1-H5/X1-X5 unchanged.\n"
                                    "- `docs/`: corrected README, reproduction, results index, citation, license proposal (not adopted).\n"
                                    "- `scripts/`: generators of this supplement.\n").encode()}
    z = out / "FedOpenID_Final_Supplement.zip"; inv = []
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arc, f in items:
            b = f.read_bytes(); zf.writestr(zipfile.ZipInfo(f"FedOpenID_Final_Supplement/{arc}", (2026, 12, 19, 0, 0, 0)), b,
                                            compress_type=zipfile.ZIP_STORED if f.suffix == ".zip" else zipfile.ZIP_DEFLATED); inv.append((arc, len(b), sha(b)))
        for arc, b in gen.items():
            zf.writestr(f"FedOpenID_Final_Supplement/{arc}", b); inv.append((arc, len(b), sha(b)))
        s = io.StringIO(); w = csv.writer(s, lineterminator="\n"); w.writerow(["path", "bytes", "sha256"]); w.writerows(inv)
        zf.writestr("FedOpenID_Final_Supplement/PACKAGE_INVENTORY.csv", s.getvalue())
        zf.writestr("FedOpenID_Final_Supplement/SHA256SUMS.txt", "".join(f"{h}  {p}\n" for p, _, h in inv))
    with zipfile.ZipFile(z) as zf:
        test = zf.testzip() is None and all(sha(zf.read(f"FedOpenID_Final_Supplement/{p}")) == h for p, _, h in inv)
        nested = {}
        for p, _, _ in inv:  # nested snapshot zips must also test clean
            if p.endswith(".zip"):
                nz = zipfile.ZipFile(io.BytesIO(zf.read(f"FedOpenID_Final_Supplement/{p}"))); nested[p] = nz.testzip() is None
    Path(str(z) + ".sha256").write_text(f"{sha(z.read_bytes())}  {z.name}\n")
    verify = {}
    for side in sorted(out.glob("*.zip.sha256")):
        exp, name = side.read_text().split(); zp = out / name; act = sha(zp.read_bytes())
        with zipfile.ZipFile(zp) as zf2:
            ok = zf2.testzip() is None
        verify[name] = dict(bytes=zp.stat().st_size, entries=len(zipfile.ZipFile(zp).namelist()), sha256=act, sidecar_match=act == exp, testzip_ok=ok)
    rep = dict(commit=head, built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), supplement_payload_files=len(inv),
               supplement_rehash_ok=test, nested_zip_ok=nested, all_export_zips=verify)
    (out / "SUPPLEMENT_REPORT.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
