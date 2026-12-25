"""Phase VIII: build the two transfer ZIPs (manuscript package, GitHub-ready code package). Read-only on the project.

    .venv/Scripts/python.exe scripts/phase8_build_exports.py --out <EXPORT_DIR>

Code package    = files tracked at HEAD, minus manuscript/ and dataset-derived rows (see DATA_RESTORE.md).
Manuscript pkg  = manuscript sources, reports, specs, plans, configs, audits, final result tables/figures,
                  statistics, analysis/figure scripts, small dataset metadata. No raw data, checkpoints,
                  per-row predictions, caches, .venv.
Each ZIP holds PACKAGE_INVENTORY.csv (path,bytes,sha256) and SHA256SUMS.txt; a sidecar <zip>.sha256 is written.
Integrity test: zipfile.testzip() + every member re-hashed against the inventory.
Refuses to run with uncommitted changes to tracked files.
"""
from __future__ import annotations
import argparse, csv, fnmatch, hashlib, io, json, re, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROWS = ["data_manifests/*/*.pkl", "data_manifests/*/development.csv.gz", "data_manifests/*/seen_holdout.csv.gz"]
SUPERSEDED_LOCAL = ["data_manifests/exec_cache_ciciomt2024_test/*"]  # v1.0 35-feature cache record (superseded; holds a local path)
PATH_RX = re.compile(rb"[A-Za-z]:[\\/]{1,2}(?:Users|essay|Papers|aynaz|FedOpenID|data|temp)", re.I)
RUN_FILES = [
    "runs/confirmation/figures/*", "runs/confirmation/tables/*", "runs/confirmation/primary_hypotheses.csv",
    "runs/confirmation/secondary_summary.csv", "runs/confirmation/endpoints_per_run.csv", "runs/confirmation/run_integrity.csv",
    "runs/confirmation/independent_recompute.json",
    "runs/external/figures/*", "runs/external/tables/*", "runs/external/primary_hypotheses.csv", "runs/external/secondary_summary.csv",
    "runs/external/endpoints_per_run.csv", "runs/external/run_integrity.csv", "runs/external/independent_verification.json",
    "runs/external_sens/primary_hypotheses.csv", "runs/external_sens/secondary_summary.csv", "runs/external_sens/endpoints_per_run.csv",
    "runs/external_sens/run_integrity.csv",
    "runs/phase4/citation_check.csv", "runs/phase7/transfer/*", "runs/phase7/precision/*", "runs/phase7/VALIDATION_REPORT.json",
    "runs/phase7/retrain_comparison.csv", "runs/phase8/*", "historical_results/README_PROVENANCE.txt"]
MS_TRACKED = ["manuscript/*", "audit/*", "docs/*", "configs/*", "validation_package/*", "scripts/*", "fedopenid/*", "baselines/*",
              "tests/*", "*.md", "*.csv", "*.json", "*.txt", "data_manifests/*.json", "data_manifests/*/cache_metadata.json",
              "data_manifests/*/counts.csv", "data_manifests/*/split_metadata.json", "data_manifests/*/protocol.json",
              "data_manifests/*/reserved_metadata.json", "data_manifests/*/reserved_overlap_checks.csv", "data_manifests/ciciomt2024/*",
              "data_manifests/*/overlap_with_ciciot2023_dev.csv"]


def git(*a):
    return subprocess.run(["git", *a], cwd=PROJECT, capture_output=True, text=True, check=True).stdout


def match(p, pats):
    return any(fnmatch.fnmatchcase(p, q) and p.count("/") == q.count("/") for q in pats)  # '*' never crosses folders


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(zpath, root, files, readme, meta):
    inv, rows = [], []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in sorted(set(files)):
            b = (PROJECT / rel).read_bytes(); z.writestr(f"{root}/{rel}", b); inv.append((rel, len(b), sha(b)))
        flagged = [rel for rel, _, _ in inv if PATH_RX.search((PROJECT / rel).read_bytes()[:5_000_000])]
        extra = {"PACKAGE_README.md": readme.encode(),
                 "PACKAGE_METADATA.json": json.dumps({**meta, "files": len(inv), "bytes_uncompressed": sum(s for _, s, _ in inv),
                                                      "files_with_recorded_local_paths": flagged}, indent=1).encode()}
        for n, b in extra.items():
            z.writestr(f"{root}/{n}", b); inv.append((n, len(b), sha(b)))
        buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["path", "bytes", "sha256"]); w.writerows(inv)
        z.writestr(f"{root}/PACKAGE_INVENTORY.csv", buf.getvalue())
        z.writestr(f"{root}/SHA256SUMS.txt", "".join(f"{h}  {p}\n" for p, _, h in inv))
    # integrity test
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip(); ok = all(sha(z.read(f"{root}/{p}")) == h for p, _, h in inv)
    zsha = sha(zpath.read_bytes()); Path(str(zpath) + ".sha256").write_text(f"{zsha}  {zpath.name}\n")
    return dict(zip=str(zpath), bytes=zpath.stat().st_size, members=len(inv) + 2, payload_files=len(inv) - 2,
                testzip_ok=bad is None, rehash_ok=ok, sha256=zsha, files_with_recorded_local_paths=flagged)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("uncommitted changes to tracked files; commit first")
    head = git("rev-parse", "HEAD").strip(); tracked = [p for p in git("ls-files").splitlines() if (PROJECT / p).is_file()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(commit=head, branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(), built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    code = [p for p in tracked if not p.startswith("manuscript/") and not match(p, DATA_ROWS + SUPERSEDED_LOCAL)]
    code_readme = (f"# FedOpenID: source code package\n\nCommit `{head}`. Contents: files tracked at that commit, excluding `manuscript/` "
                   "(shipped in the manuscript package) and all dataset-derived rows (execution caches `*.pkl`, `development.csv.gz`, "
                   "`seen_holdout.csv.gz`). Restore data with `DATA_RESTORE.md`; set up with `setup_env.ps1` / `requirements-lock.txt`; "
                   "reproduction: `REPRODUCE.md`, `validation_package/README.md`. No .git directory, virtual environment, checkpoints or "
                   "credentials are included.\n\nInit as a repository: `git init && git add . && git commit -m \"FedOpenID\"`.\n\n"
                   "Note: frozen, SHA-256-pinned plans, metadata and build scripts record the original raw-data locations (provenance only; "
                   "editing them would break the hash freeze). They are listed in PACKAGE_METADATA.json -> files_with_recorded_local_paths.\n")
    ms_tr = [p for p in tracked if match(p, MS_TRACKED) and not match(p, DATA_ROWS + SUPERSEDED_LOCAL)
             and not p.startswith("configs/historical/") or p.startswith("manuscript/")]
    ms_runs = [str(f.relative_to(PROJECT)).replace("\\", "/") for g in RUN_FILES for f in PROJECT.glob(g) if f.is_file()]
    ms_readme = (f"# FedOpenID: manuscript and review package\n\nCommit `{head}`.\n\n"
                 "Start with: `PHASE8_Q1_REVIEW.md`, `PUBLICATION_READINESS_REPORT.md`, `PROPOSED_MANUSCRIPT_OUTLINE.md`, "
                 "`FINAL_CLAIM_EVIDENCE_MATRIX.csv`, `PHASE7_FINAL_AUDIT.md`, `PHASE6_FINAL_REPORT.md`, `PHASE5_CONFIRMATORY_REPORT.md`.\n\n"
                 "| Need | Where |\n|---|---|\n| Original manuscript, LaTeX, bibliography, figures | `manuscript/` (obsolete V1 draft; see `audit/MANUSCRIPT_CLAIM_AUDIT.csv`) |\n"
                 "| Algorithm specs, equations, pseudocode | `V2_FINAL_CANDIDATE_SPEC.md`, `V2_ALGORITHM_SPECIFICATION.md`, `FINAL_ALGORITHM_SPEC.md` (erratum I-02), `HIERARCHICAL_NOVELTY_SPEC.md`, code `fedopenid/` |\n"
                 "| Datasets, splits, harmonization | `DATASET_AUDIT.json`, `GROUPED_DATA_PROTOCOL.md`, `EXTERNAL_EVALUATION_PROTOCOL.md`, `configs/feature_harmonization_v2.csv`, `configs/feature_schema_transfer_*.json`, `data_manifests/*` metadata |\n"
                 "| Pre-registered plans and approvals | `FINAL_CONFIRMATION_PLAN.json`, `EXTERNAL_EVALUATION_PLAN.json`, `configs/*APPROVAL*.json`, `configs/EXECUTION_AMENDMENT_A1_MONITOR.json` |\n"
                 "| Phase reports and audits | `PHASE*_*.md`, `AUDIT_REPORT.md`, `audit/` |\n"
                 "| CICIoT2023 confirmatory results | `HYPOTHESIS_TEST_RESULTS.csv`, `CONFIRMATORY_RESULTS_PER_SEED.csv`, `FINAL_STATISTICAL_ANALYSIS.md`, `runs/confirmation/` |\n"
                 "| CICIoMT2024 external results | `EXTERNAL_HYPOTHESIS_RESULTS.csv`, `EXTERNAL_RESULTS_PER_SEED.csv`, `EXTERNAL_STATISTICAL_ANALYSIS.md`, `runs/external/`, `runs/external_sens/` |\n"
                 "| Publication figures/tables + editable sources | `runs/*/figures`, `runs/*/tables`; generators `scripts/phase5_figures_tables.py`, `scripts/phase6_figures_tables.py` |\n"
                 "| Baselines, ablations, sensitivity | `ROBUST_AGGREGATION_COMPARISON.csv`, `V2_ABLATION_RESULTS.csv`, `SENSITIVITY_ANALYSIS.csv`, `PAIRED_COMPARISONS.csv` |\n"
                 "| Diagnostics (transfer, precision, Central, scoring cross-check, cost) | `runs/phase7/`, `runs/phase8/` |\n\n"
                 "Excluded: raw datasets, checkpoints, per-row predictions, caches, virtual environments, intermediate run folders "
                 "(all hash-listed in the validation package).\n")
    r1 = build(out / "FedOpenID_Manuscript_Package.zip", "FedOpenID_Manuscript_Package", ms_tr + ms_runs, ms_readme, meta)
    r2 = build(out / "FedOpenID_Git_Code.zip", "FedOpenID", code, code_readme, meta)
    rep = dict(commit=head, manuscript=r1, code=r2); (out / "EXPORT_REPORT.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "files_with_recorded_local_paths"} | {"n_path_files": len(v["files_with_recorded_local_paths"])}
                      for k, v in rep.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
