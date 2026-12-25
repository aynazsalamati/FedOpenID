"""Build the portable validation package (Phase VII) for an independent check on a second PC. Copies, never moves; reads only.
Contents: a git archive of the committed code (exact commit recorded), environment files, data manifests and the hash-pinned
execution caches, every Phase V and Phase VI run's checkpoints / predictions / saved external rows / logs / records, the final
result files, and a SHA-256 manifest of every packaged file. Raw CICIoT2023 / CICIoMT2024 CSVs are NOT copied (obtain them from
the publishers; their per-file SHA-256 lists are included so they can be verified).
    .venv/Scripts/python.exe scripts/phase7_build_validation_package.py --out "<VALIDATION_PACKAGE>" [--tier core|full] [--dry-run]
core  : everything both independent verifiers and the retraining check need (predictions.csv, external npz, checkpoints, logs).
full  : additionally the per-run client_assignment.csv, calibration_scores.csv and preprocessing_initial_rows.csv."""
import argparse, hashlib, json, shutil, subprocess, sys, tarfile, io, time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
HEAVY_OPTIONAL = {"client_assignment.csv", "calibration_scores.csv", "preprocessing_initial_rows.csv"}
DATA = ["data_manifests/exec_cache_dev_seen", "data_manifests/exec_cache_confirm", "data_manifests/exec_cache_ciciomt2024_test_v2",
        "data_manifests/ciciot2023_grouped_dev_seen", "data_manifests/ciciot2023_grouped_confirm", "data_manifests/ciciot2023_grouped_dev",
        "data_manifests/ciciomt2024", "data_manifests/ciciot2023_source_sha256.json"]
RUN_ROOTS = ["runs/confirmation", "runs/external", "runs/external_sens"]
EXTRA = ["runs/phase7", "runs/phase6/rehearsal_sens/v2.1_equivalence.json"]


def sha(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tier", default="core", choices=["core", "full"])
    ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args(); out = Path(a.out)
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT, capture_output=True, text=True).stdout.strip():
        sys.exit("refusing: tracked files have uncommitted changes; commit first so the package code equals a recorded commit")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True).stdout.strip()
    files = []  # (src, rel)
    for d in DATA + EXTRA:
        p = PROJECT / d
        files += [(f, f.relative_to(PROJECT)) for f in ([p] if p.is_file() else sorted(p.rglob("*"))) if f.is_file()]
    for r in RUN_ROOTS:
        for f in sorted((PROJECT / r).rglob("*")):
            if f.is_file() and not (a.tier == "core" and f.name in HEAVY_OPTIONAL) and f.suffix != ".lock":
                files.append((f, f.relative_to(PROJECT)))
    size = sum(f.stat().st_size for f, _ in files)
    print(f"commit {commit}  tier {a.tier}  files {len(files)}  data+runs {size / 2 ** 30:.2f} GiB", flush=True)
    if a.dry_run:
        return
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "archive", "--format=tar", commit], cwd=PROJECT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(out, filter="data")
    t0 = time.time()
    for i, (src, rel) in enumerate(files):
        dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
        if i % 5000 == 0:
            print(f"  copied {i}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    sums = [f"{sha(f)}  {f.relative_to(out).as_posix()}" for f in sorted(out.rglob("*")) if f.is_file()]
    (out / "PACKAGE_SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf8")
    meta = dict(commit=commit, tier=a.tier, built=time.strftime("%Y-%m-%d %H:%M:%S"), files=len(sums), bytes=sum((out / s.split("  ", 1)[1]).stat().st_size for s in sums),
                python=sys.version.split()[0], note="Raw CICIoT2023/CICIoMT2024 CSVs not included; verify them with data_manifests/*source_sha256.json")
    (out / "PACKAGE_METADATA.json").write_text(json.dumps(meta, indent=1) + "\n"); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
