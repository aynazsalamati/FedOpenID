"""Run the frozen Phase III-B V2 verification plan (configs/PHASE3B_VERIFICATION_PLAN.json).

    .venv\\Scripts\\python.exe scripts/phase3b_experiments.py [--workers 12]
Idempotent (skips runs with metrics.json); commands appended to runs/phase3b/COMMANDS.txt; plan hash checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from phase3_experiments import run  # noqa: E402

PLAN_F = PROJECT / "configs/PHASE3B_VERIFICATION_PLAN.json"
OUT = PROJECT / "runs/phase3b/verification"
PY = sys.executable


def jobs(plan):
    f = plan["fixed_config"]; out = []
    for sc, s in plan["scenarios"].items():
        pr = plan["protocols"][s["protocol"]]
        for arm, flags in plan["arms"].items():
            for seed in plan["seeds"]:
                d = OUT / sc / f"{arm}__seed{seed}"
                cmd = [PY, "scripts/train_federated.py", "--prepared-dev", pr["cache"], "--manifest", pr["manifest"], "--development",
                       "--seed", str(seed), "--clients", str(s["clients"]), "--rounds", str(s["rounds"]), "--steps", str(s["steps"]),
                       "--rho", str(f["rho"]), "--scenario", f["scenario"], "--class-balance", "--hidden", *map(str, f["hidden"]),
                       "--xi", str(f["xi"]), "--exponent", str(f["exponent"]), "--score-mode", f["score_mode"], "--out", str(d)]
                out.append((d, cmd + s["flags"] + flags))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    digest = hashlib.sha256(PLAN_F.read_bytes()).hexdigest()
    frozen = (PROJECT / "configs/PHASE3B_VERIFICATION_PLAN.sha256").read_text().split()[0]
    if digest != frozen:
        raise SystemExit(f"plan hash {digest} != frozen {frozen}")
    js = jobs(json.loads(PLAN_F.read_text())); OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "COMMANDS.txt", "a", encoding="utf8") as fh:
        fh.writelines(subprocess.list2cmdline(c) + "\n" for _, c in js)
    fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (d, rc) in enumerate(ex.map(run, js)):
            if rc:
                fails.append(str(d)); print("FAILED", d, flush=True)
            if i % 100 == 0:
                print(f"{i + 1}/{len(js)}", flush=True)
    (OUT / "FAILURES.json").write_text(json.dumps(fails, indent=1)); print("failures", len(fails))


if __name__ == "__main__":
    main()
