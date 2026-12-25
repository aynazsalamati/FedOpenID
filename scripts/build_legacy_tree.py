"""Assemble an isolated, runnable copy of the ORIGINAL historical scripts for scripts/legacy_equivalence.py.

Nothing under historical_code/ or the original extracted archives is modified: files are copied.
Layout produced (what the historical scripts expect relative to their own location):

  OUT/fedopenid/fedopenid_framework/            <- historical_code/framework_newer/*
  OUT/fedopenid/fedopenid_framework/train_federated_old.py   <- framework_older_FedOpenID_complete/train_federated.py
  OUT/fedopenid/fedopenid_framework/train_federated_new.py   <- framework_newer/train_federated.py
  OUT/fedopenid/fedopenid_framework/train_federated.py       <- older engine (as in the tree actually used)
  OUT/fedopenid/fedopenid_framework/splits/file_pilot/       <- data_manifests/ciciot2023_file_pilot/
  OUT/fedopenid/fedopenid_framework/cache/file_development/  <- data_manifests/ciciot2023_dev_cache/
  OUT/fedopenid/fedopenid_baseline_code/        <- historical_code/baseline/  (supplies train_baseline,
                                                   whose absence caused the original ModuleNotFoundError)

    .venv\\Scripts\\python.exe scripts/build_legacy_tree.py --out <EMPTY_DIR>
    .venv\\Scripts\\python.exe scripts/legacy_equivalence.py --legacy-tree <EMPTY_DIR> --out runs/legacy_equivalence
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
H = PROJECT / "historical_code"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; give a new directory")
    fw = out / "fedopenid" / "fedopenid_framework"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(H / "framework_newer", fw, ignore=ignore, copy_function=shutil.copyfile)
    shutil.copyfile(H / "framework_older_FedOpenID_complete" / "train_federated.py", fw / "train_federated_old.py")
    shutil.copyfile(H / "framework_newer" / "train_federated.py", fw / "train_federated_new.py")
    # the tree used for runs/legacy_equivalence had the older engine as train_federated.py (unused by the cases)
    shutil.copyfile(H / "framework_older_FedOpenID_complete" / "train_federated.py", fw / "train_federated.py")
    shutil.copytree(PROJECT / "data_manifests" / "ciciot2023_file_pilot", fw / "splits" / "file_pilot", copy_function=shutil.copyfile)
    shutil.copytree(PROJECT / "data_manifests" / "ciciot2023_dev_cache", fw / "cache" / "file_development", copy_function=shutil.copyfile)
    shutil.copytree(H / "baseline", out / "fedopenid" / "fedopenid_baseline_code", ignore=ignore, copy_function=shutil.copyfile)
    for p in out.rglob("*"):
        if p.is_file():
            p.chmod(0o644)  # copies of read-only originals must be writable copies, originals stay read-only
    print(f"Legacy tree assembled at {out}")


if __name__ == "__main__":
    main()
