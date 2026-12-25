"""Execute the frozen Phase II plan (configs/experiment_plan_10seed.json): Tracks A, B and C.

    .venv\\Scripts\\python.exe scripts/phase2_experiments.py --out runs/phase2/experiments [--workers 12]

Idempotent: a run with metrics.json is not repeated. Every command is written to COMMANDS.txt before it runs.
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

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
PLAN = PROJECT / "configs/experiment_plan_10seed.json"
PY = sys.executable
DATA = ["--prepared-dev", "data_manifests/ciciot2023_dev_cache", "--manifest", "data_manifests/ciciot2023_file_pilot/manifest.csv", "--development"]


def fed_cmd(plan, steps, seed, meth, out, known_only=False, extra=()):
    c = plan["common_config"]; m = plan["methods"][meth]
    cmd = [PY, "scripts/train_federated.py", *DATA, "--seed", str(seed), "--clients", str(c["clients"]), "--rounds", str(c["rounds"]),
           "--steps", str(steps), "--rho", str(c["rho"]), "--scenario", c["scenario"], "--class-balance", "--hidden", *map(str, c["hidden"]),
           "--xi", str(c["xi"]), "--exponent", str(c["exponent"]), "--reference", m["reference"], "--score-mode", m["train_score_mode"]]
    if m["reference"] == "federated":
        cmd += ["--ablation", m["ablation"]]
    if known_only:
        cmd += ["--known-only"]
    return cmd + list(extra) + ["--out", str(out)]


def base_cmd(plan, seed, meth, out, assign, known_only=False):
    m = plan["methods"][meth]
    cmd = [PY, "scripts/run_baseline.py", "--model", m["model"], *DATA, "--seed", str(seed), "--rho", str(plan["common_config"]["rho"]),
           "--assignment-from", str(assign), "--out", str(out)]
    cmd += ["--epochs", str(m["epochs"])] if m["model"] == "sklearn_mlp" else ["--max-iter", str(m["max_iter"])]
    return cmd + (["--known-only"] if known_only else [])


def schedule(seed, part, K=4, rounds=8):
    if part >= 1:
        return [list(range(K))] * rounds
    rng = np.random.default_rng([seed, 7919, round(100 * part)])
    return [sorted(int(k) for k in rng.choice(K, size=round(K * part), replace=False)) for _ in range(rounds)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(); out = (PROJECT / a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text()); digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    recorded = (PROJECT / "configs/experiment_plan_10seed.json.sha256").read_text().split()[0]
    if digest != recorded:
        raise SystemExit(f"Plan hash {digest} != frozen {recorded}")
    (out / "PLAN_SHA256.txt").write_text(digest)
    tr = plan["tracks"]; fed_methods = [m for m, v in plan["methods"].items() if v["engine"] == "train_federated"]
    base_methods = [m for m, v in plan["methods"].items() if v["engine"] == "run_baseline"]
    stage1, stage2 = [], []
    for tname in ("A_historical", "B_extended"):
        t = tr[tname]; tdir = out / f"track_{tname[0]}"
        for s in t["seeds"]:
            for m in fed_methods:
                stage1.append((tdir / f"{m}__seed{s}", fed_cmd(plan, t["steps"], s, m, tdir / f"{m}__seed{s}")))
            for m in t["known_only_controls"]:
                if m in fed_methods:
                    d = tdir / f"{m}__known_only__seed{s}"; stage1.append((d, fed_cmd(plan, t["steps"], s, m, d, True)))
        # checkpoint-reuse verification: independent softmax-mode training of fed_full, seed 42
        d = tdir / "VERIFY_fed_full_softmax_trained__seed42"
        stage1.append((d, fed_cmd(plan, t["steps"], 42, "fed_full", d)[:-2] + ["--score-mode", "softmax", "--out", str(d)]))
    # baselines are budget-independent: once per seed, on the Track A fed_full assignment
    bdir = out / "baselines"
    for s in tr["A_historical"]["seeds"]:
        for m in base_methods:
            stage2.append((bdir / f"{m}__seed{s}", base_cmd(plan, s, m, bdir / f"{m}__seed{s}", out / f"track_A/fed_full__seed{s}")))
            stage2.append((bdir / f"{m}__known_only__seed{s}", base_cmd(plan, s, m, bdir / f"{m}__known_only__seed{s}",
                                                                        out / f"track_A/fed_full__known_only__seed{s}", True)))
    c = tr["C_partial_participation"]; cdir = out / "track_C"; (cdir / "schedules").mkdir(parents=True, exist_ok=True)
    for part in c["participation"]:
        for s in c["seeds"]:
            f = cdir / "schedules" / f"p{round(100 * part):03d}_seed{s}.json"
            if not f.exists():  # generated before any Track C training; never regenerated
                f.write_text(json.dumps(dict(seed=s, participation=part, rule=c["schedule_rule"], schedule=schedule(s, part)), indent=1))
            for m in c["methods"]:
                d = cdir / f"p{round(100 * part):03d}" / f"{m}__seed{s}"
                stage1.append((d, fed_cmd(plan, c["steps"], s, m, d, extra=["--participation", str(part), "--participation-schedule", str(f)])))
    with open(out / "COMMANDS.txt", "a", encoding="utf8") as fh:
        for d, cmd in stage1 + stage2:
            fh.write(subprocess.list2cmdline([Path(x).name if x == PY else x for x in cmd]) + "\n")

    def run(item):
        d, cmd = item
        if (d / "metrics.json").exists():
            return d, 0, 0.0
        t0 = time.perf_counter(); d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
        (d / "execution.log").write_text(subprocess.list2cmdline(cmd) + "\n\n" + r.stdout + r.stderr, encoding="utf8")
        return d, r.returncode, time.perf_counter() - t0

    fails = []
    for name, stage in (("stage1", stage1), ("stage2", stage2)):
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (d, rc, dt) in enumerate(ex.map(run, stage)):
                if rc:
                    fails.append(str(d)); print("FAILED", d, flush=True)
                if i % 25 == 0:
                    print(f"{name} {i + 1}/{len(stage)} {d.relative_to(out)} {dt:.1f}s", flush=True)
    # stage 3: softmax rescoring of every prototype checkpoint (single process, data loaded once)
    sys.path.insert(0, str(PROJECT / "scripts")); from phase2_rescore import load_data, rescore  # noqa: E402
    data = load_data(); n = 0
    for d, _ in stage1:
        if d.name.startswith("VERIFY") or "known_only" in d.name or not (d / "bundle.json").exists():
            continue
        if json.loads((d / "bundle.json").read_text())["score_mode"] != "prototype":
            continue
        o = d.parent / (d.name + "__softmax_rescored")
        if not (o / "metrics.json").exists():
            rescore(d, o, data); n += 1
    print("rescored", n, "failures", len(fails))
    (out / "FAILURES.json").write_text(json.dumps(fails, indent=1))


if __name__ == "__main__":
    main()
