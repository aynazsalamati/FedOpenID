"""Run the frozen Phase II convergence grid (configs/phase2_convergence.json) and summarise it.

    .venv\\Scripts\\python.exe scripts/phase2_convergence.py --out runs/phase2/convergence
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
CFG = PROJECT / "configs/phase2_convergence.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text()); f = cfg["fixed"]
    (out / "grid_config_sha256.txt").write_text(hashlib.sha256(CFG.read_bytes()).hexdigest())
    rows = []
    for b, bud in cfg["budgets"].items():
        for mname, margs in cfg["methods"].items():
            for s in cfg["seeds"]:
                d = out / f"{b}__{mname}__seed{s}"
                if not a.summarise_only and not (d / "metrics.json").exists():
                    cmd = [sys.executable, "scripts/train_federated.py", "--prepared-dev", "data_manifests/ciciot2023_dev_cache",
                           "--manifest", "data_manifests/ciciot2023_file_pilot/manifest.csv", "--development", "--seed", str(s),
                           "--clients", str(f["clients"]), "--rounds", str(bud["rounds"]), "--steps", str(bud["steps"]),
                           "--rho", str(f["rho"]), "--scenario", f["scenario"], "--class-balance",
                           "--hidden", *map(str, f["hidden"]), *margs, "--out", str(d)]
                    r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
                    (out / f"{d.name}.log").write_text(r.stdout + r.stderr)
                    if r.returncode:
                        print("FAILED", d.name); continue
                conv = pd.read_csv(d / "convergence.csv"); m = json.loads((d / "metrics.json").read_text())
                rr = json.loads((d / "run_record.json").read_text()); comm = pd.read_csv(d / "communication.csv")
                last = conv.iloc[-1]
                rows.append(dict(budget=b, method=mname, seed=s, rounds=bud["rounds"], steps=bud["steps"],
                                 final_train_loss=last["global_train_loss"], final_val_loss=last["val_loss"],
                                 final_val_accuracy=last["val_accuracy"], final_val_macro_f1=last["val_macro_f1"],
                                 final_grad_norm=last["global_grad_norm"], final_param_change=last["param_change_norm"],
                                 min_val_loss=conv["val_loss"].min(), round_of_min_val_loss=int(conv["val_loss"].idxmin()),
                                 dev_unknown_auroc=m.get("unknown_auroc"), runtime_s=rr.get("runtime_seconds"),
                                 upload_bytes=comm["upload_received_bytes"].sum() if "upload_received_bytes" in comm else None))
    df = pd.DataFrame(rows); df.to_csv(out / "convergence_summary.csv", index=False)
    g = df.groupby(["budget", "method"])[["final_train_loss", "final_val_loss", "final_val_accuracy", "final_val_macro_f1",
                                          "final_grad_norm", "dev_unknown_auroc", "runtime_s", "upload_bytes"]].agg(["mean", "std"])
    g.to_csv(out / "convergence_by_budget_method.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df.groupby(["budget", "method"])[["final_train_loss", "final_val_loss", "final_val_accuracy", "final_val_macro_f1", "final_grad_norm", "dev_unknown_auroc", "runtime_s"]].mean().round(4))


if __name__ == "__main__":
    main()
