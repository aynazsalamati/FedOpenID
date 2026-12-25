"""Run the frozen Phase III-A candidate plan (CANDIDATE_EXPERIMENT_PLAN.json).

    stage 1 : .venv\\Scripts\\python.exe scripts/phase3_experiments.py --stage 1
    stage 2 : .venv\\Scripts\\python.exe scripts/phase3_experiments.py --stage 2   (reads configs/phase3_combo_decision.json)
Idempotent; every command is appended to runs/phase3/COMMANDS.txt; plan hash checked against configs/CANDIDATE_EXPERIMENT_PLAN.sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PLAN_F = PROJECT / "CANDIDATE_EXPERIMENT_PLAN.json"
OUT = PROJECT / "runs/phase3"
PY = sys.executable


def base(plan, proto, seed, out):
    p = plan["protocols"][proto]; f = plan["fixed_config"]; b = plan["budget"]
    return [PY, "scripts/train_federated.py", "--prepared-dev", p["cache"], "--manifest", p["manifest"], "--development", "--seed", str(seed),
            "--clients", str(f["clients"]), "--rounds", str(b["rounds"]), "--steps", str(b["steps"]), "--rho", str(f["rho"]),
            "--scenario", f["scenario"], "--class-balance", "--hidden", *map(str, f["hidden"]), "--xi", str(f["xi"]),
            "--exponent", str(f["exponent"]), "--score-mode", "prototype", "--out", str(out)]


def jobs(plan, stage):
    arms = dict(plan["arms_stage1"])
    dec = json.loads((PROJECT / "configs/phase3_combo_decision.json").read_text()) if stage >= 2 else None
    if stage == 2:
        arms = {"V2_combo": dec["combo_flags"]}
    out = []
    if stage == 3:  # post-hoc addendum (configs/phase3_posthoc_addendum.json); never used for selection
        add = json.loads((PROJECT / "configs/phase3_posthoc_addendum.json").read_text()); w = add["w2_realdata"]
        allarms = dict(plan["arms_stage1"], V2_combo=dec["combo_flags"])
        for sc, sflags in w["scenarios"].items():
            for name in w["arms"]:
                for s in w["seeds"]:
                    d = OUT / "G_posthoc_w2" / sc / f"{name}__seed{s}"
                    cmd = base(plan, "G_grouped", s, d); i = cmd.index("--steps"); cmd[i + 1] = str(w["steps"])
                    out.append((d, cmd + allarms[name] + sflags))
        so = [f for f in dec["combo_flags"]]
        if "class_preserving" in so:
            i = so.index("--shift-mode"); so = so[:i] + so[i + 2:] + ["--ablation", "no-shift"]
        arms = {"V2_combo_shift_off": so}
        for proto in plan["protocols"]:
            for s in plan["seeds"]:
                d = OUT / "posthoc" / proto / f"V2_combo_shift_off__seed{s}"; out.append((d, base(plan, proto, s, d) + so))
        for sc, sflags in plan["stress_scenarios_G"].items():
            for s in plan["seeds"]:
                d = OUT / "posthoc" / "G_stress" / sc / f"V2_combo_shift_off__seed{s}"; out.append((d, base(plan, "G_grouped", s, d) + so + sflags))
        return out
    for proto in plan["protocols"]:
        for name, flags in arms.items():
            for s in plan["seeds"]:
                d = OUT / proto / f"{name}__seed{s}"; out.append((d, base(plan, proto, s, d) + flags))
    for sc, sflags in plan["stress_scenarios_G"].items():
        for name in plan["stress_arms"]:
            if name not in arms:
                continue
            for s in plan["seeds"]:
                d = OUT / "G_stress" / sc / f"{name}__seed{s}"; out.append((d, base(plan, "G_grouped", s, d) + arms[name] + sflags))
    return out


def run(item):
    d, cmd = item
    if (d / "metrics.json").exists():
        return d, 0
    d.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
    (d / "execution.log").write_text(subprocess.list2cmdline(cmd) + f"\n\nwall {time.perf_counter() - t0:.2f}s\n\n" + r.stdout + r.stderr, encoding="utf8")
    return d, r.returncode


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(PLAN_F.read_bytes()).hexdigest()
    frozen = (PROJECT / "configs/CANDIDATE_EXPERIMENT_PLAN.sha256").read_text().split()[0]
    if digest != frozen:
        raise SystemExit(f"plan hash {digest} != frozen {frozen}")
    plan = json.loads(PLAN_F.read_text()); js = jobs(plan, a.stage)
    with open(OUT / "COMMANDS.txt", "a", encoding="utf8") as fh:
        fh.writelines(f"# stage {a.stage}\n" if i == 0 else "" for i in range(1))
        fh.writelines(subprocess.list2cmdline(c) + "\n" for _, c in js)
    fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (d, rc) in enumerate(ex.map(run, js)):
            if rc:
                fails.append(str(d)); print("FAILED", d, flush=True)
            if i % 50 == 0:
                print(f"{i + 1}/{len(js)}", flush=True)
    (OUT / f"FAILURES_stage{a.stage}.json").write_text(json.dumps(fails, indent=1)); print("failures", len(fails))


if __name__ == "__main__":
    main()
