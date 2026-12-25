"""Run records: exact command, exit code, seed, config, code hash, dataset hashes, environment."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("fedopenid", "baselines", "scripts")


def code_hashes():
    files = {}
    for d in CODE_DIRS:
        for f in sorted((PROJECT / d).rglob("*.py")):
            files[f.relative_to(PROJECT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    tree = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in files.items()).encode()).hexdigest()
    return tree, files


def environment():
    pk = {}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return dict(python=platform.python_version(), executable=sys.executable, platform=platform.platform(),
                processor=platform.processor(), packages=pk)


class RunRecord:
    def __init__(self, out_dir, kind):
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        tree, files = code_hashes()
        self.rec = dict(kind=kind, command=[sys.executable] + sys.argv, cwd=os.getcwd(),
                        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_tree_sha256=tree, code_files_sha256=files,
                        environment=environment(), output_directory=str(self.out.resolve()), exit_code=None, status="running")
        self.write()

    def update(self, **kw):
        self.rec.update(kw); self.write()

    def finish(self, exit_code=0, error=None):
        self.rec.update(exit_code=exit_code, status="ok" if exit_code == 0 else "failed", error=error,
                        finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), runtime_seconds=round(time.time() - self.t0, 3))
        self.write()

    def write(self):
        (self.out / "run_record.json").write_text(json.dumps(self.rec, indent=2, default=str), encoding="utf8")
