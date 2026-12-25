"""Phase XI: build the updated manuscript package, Git code package and a full-history git bundle.

    .venv/Scripts/python.exe scripts/phase11_build_packages.py --out <EXPORT_DIR>/phase11

Reuses the Phase VIII builder (inventory, SHA256SUMS, integrity re-hash, sidecar .sha256). Read-only on the project.
Earlier export ZIPs are not touched (new file names, new folder).
Manuscript package = Phase VIII manuscript-package selection + Phase IX results + Phase X/XI documents and post-hoc
                     results + the Phase X 20-seed diagnostic summaries. cdra_feasibility/ is excluded (kept separate).
Code package       = every tracked file at HEAD except manuscript/ and dataset-derived rows, plus GIT_LOG.txt.
History            = `git bundle create --all` (complete commit history and branches) with its SHA-256.
Refuses to run with uncommitted changes to tracked files.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p8", PROJECT / "scripts" / "phase8_build_exports.py")
p8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p8)

EXTRA_TRACKED = ["results/phase9/*", "results/phase9/*/*", "results/phase11_posthoc/*"]
EXTRA_UNTRACKED = ["runs/phase10/weight_diagnostics_summary.csv", "runs/phase10/weight_diagnostics_summary_runs.csv"]
PRIVATE_RX = [b"@gmail.com"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    if p8.git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("uncommitted changes to tracked files; commit first")
    head = p8.git("rev-parse", "HEAD").strip()
    tracked = [p for p in p8.git("ls-files").splitlines() if (PROJECT / p).is_file()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(commit=head, branch=p8.git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), phase="XI")
    excl = p8.DATA_ROWS + p8.SUPERSEDED_LOCAL

    # GIT_LOG.txt goes under runs/ (git-ignored), so the tracked tree stays clean.
    log = p8.git("log", "--all", "--date=iso", "--pretty=format:%h %ad %d %s")
    log_path = PROJECT / "runs" / "phase11" / "GIT_LOG.txt"; log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log + "\n", encoding="utf-8")

    code = [p for p in tracked if not p.startswith("manuscript/") and not p8.match(p, excl)] + ["runs/phase11/GIT_LOG.txt"]
    ms = [p for p in tracked if (p8.match(p, p8.MS_TRACKED + EXTRA_TRACKED) and not p8.match(p, excl)
                                 and not p.startswith("configs/historical/")) or p.startswith("manuscript/")]
    ms = [p for p in ms if not p.startswith("cdra_feasibility/")]
    ms += [str(f.relative_to(PROJECT)).replace("\\", "/") for g in p8.RUN_FILES for f in PROJECT.glob(g) if f.is_file()]
    ms += [p for p in EXTRA_UNTRACKED if (PROJECT / p).is_file()] + ["runs/phase11/GIT_LOG.txt"]

    ms_readme = (f"# FedOpenID: manuscript package (Phase XI)\n\nCommit `{head}`.\n\n"
                 "Start with `PHASE11_PUBLICATION_BLUEPRINT.md`, `PHASE11_CLAIM_EVIDENCE_MATRIX.csv`, `PHASE9_FINAL_REPORT.md`, "
                 "`PHASE11_POSTHOC_DIAGNOSTICS.md`, `PHASE11_CONTRIBUTION_DISTINCTNESS.md`, `PHASE11_CLAIM_CORRECTIONS.md`.\n\n"
                 "| Need | Where |\n|---|---|\n"
                 "| Confirmatory results (Phase IX) | `results/phase9/` (frozen plan `PHASE9_PLAN.json`) |\n"
                 "| Post-hoc diagnostics (Phase X/XI) | `results/phase11_posthoc/`, `runs/phase10/` (20-seed, superseded) |\n"
                 "| Literature | `PHASE10_LITERATURE_MATRIX.csv`, `PHASE11_LITERATURE_MATRIX_ADDENDUM.csv`, `PHASE11_FULLTEXT_LITERATURE_REVIEW.md` |\n"
                 "| Earlier phases (history) | `PHASE*_*.md`, `runs/confirmation/`, `runs/external/`, `runs/phase7/`, `runs/phase8/` |\n"
                 "| Version history | `VERSIONS.md`, `runs/phase11/GIT_LOG.txt`, git bundle shipped alongside |\n"
                 "| Old V1 manuscript (obsolete) | `manuscript/` |\n\n"
                 "Plans are pre-specified and hash-frozen, not publicly preregistered. The CDRA feasibility study is deliberately "
                 "excluded (separate from this manuscript). Excluded: raw data, checkpoints, per-row predictions, caches.\n")
    code_readme = (f"# FedOpenID: source code package (Phase XI)\n\nCommit `{head}`. All tracked files except `manuscript/` and "
                   "dataset-derived rows (rebuild per `DATA_RESTORE.md`). Includes `runs/phase11/GIT_LOG.txt`; the full history is "
                   "in the accompanying `FedOpenID_history_phase11.bundle` (`git clone FedOpenID_history_phase11.bundle`).\n")
    r1 = p8.build(out / "FedOpenID_Manuscript_Package_Phase11.zip", "FedOpenID_Manuscript_Package", ms, ms_readme, meta)
    r2 = p8.build(out / "FedOpenID_Git_Code_Phase11.zip", "FedOpenID", code, code_readme, meta)

    bundle = out / "FedOpenID_history_phase11.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"], cwd=PROJECT, check=True, capture_output=True)
    ver = subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=PROJECT, capture_output=True, text=True)
    bsha = hashlib.sha256(bundle.read_bytes()).hexdigest(); Path(str(bundle) + ".sha256").write_text(f"{bsha}  {bundle.name}\n")

    import zipfile
    private_hits = {}
    for r in (r1, r2):
        with zipfile.ZipFile(r["zip"]) as z:
            private_hits[Path(r["zip"]).name] = [n for n in z.namelist() if any(x in z.read(n) for x in PRIVATE_RX)]
    rep = dict(commit=head, manuscript=r1, code=r2,
               bundle=dict(path=str(bundle), bytes=bundle.stat().st_size, sha256=bsha, verify_ok=ver.returncode == 0),
               private_string_hits=private_hits)
    (out / "EXPORT_REPORT_PHASE11.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "files_with_recorded_local_paths"} if isinstance(v, dict) else v)
                      for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
