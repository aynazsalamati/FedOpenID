"""Plan v1.3 execution-only amendment: bit-for-bit equivalence of raw-CSV loading vs the execution cache.
(a) development mode: representative scenario/arm configurations x seeds, both loaders, fresh runs;
(b) confirm mode: completed raw-loaded confirmation runs re-executed from the cache (outputs compared for identity only; no metric is read).
Compared: all model arrays (initial, final, per-round checkpoints) exactly; every output CSV except timing columns; metrics.json and
per-family metrics with timing/provenance keys removed. Also records wall time per run for the worker benchmark."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; PY = sys.executable
P = json.loads((PROJECT / "FINAL_CONFIRMATION_PLAN.json").read_text()); F = P["fixed_config"]
OUT = PROJECT / "runs/phase5/exec_equivalence"; RAW = P["raw_root"]; SRC = "data_manifests/ciciot2023_source_sha256.json"
DEVM = "data_manifests/ciciot2023_grouped_dev_seen/manifest.csv"; CONFM = "data_manifests/ciciot2023_grouped_confirm/manifest.csv"
CFG = [("clean_K4_8x60", "V2"), ("rev_x5_K4", "V1_full"), ("att3of8_x3", "SC_clipmedian"), ("dir01_x3_K4", "RA_geomedian"),
       ("part05_x3_K8", "FedAvg"), ("clean_K8_8x15", "Central")]
CONF_RERUN = ["clean_K4_8x60/V2__seed1000", "clean_K4_8x60/V2__seed1007", "clean_K4_8x60/V1_full__seed1003"]
TIMING = ("second", "time", "wall", "provenance", "runtime", "data_root", "cache", "manifest", "source", "config", "out", "argv", "date")


def cmd(sc, arm, seed, loader, mode, out):
    s = P["scenarios"][sc]
    data = {("raw", "dev"): ["--data", RAW, "--manifest", DEVM, "--source-sha256", SRC, "--development"],
            ("cache", "dev"): ["--prepared-cache", "data_manifests/exec_cache_dev_seen", "--manifest", DEVM, "--development"],
            ("cache", "confirm"): ["--prepared-cache", "data_manifests/exec_cache_confirm", "--manifest", CONFM, "--known-only"]}[(loader, mode)]
    return [PY, "scripts/train_federated.py", *data, "--seed", str(seed), "--clients", str(s["clients"]), "--rounds", str(s["rounds"]), "--steps", str(s["steps"]),
            "--rho", str(F["rho"]), "--scenario", F["scenario"], "--class-balance", "--hidden", *map(str, F["hidden"]), "--xi", str(F["xi"]),
            "--exponent", str(F["exponent"]), "--score-mode", F["score_mode"], "--out", str(out)] + s["flags"] + P["arms"][arm]


def run(item):
    c, out = item; t = time.perf_counter(); r = subprocess.run(c, cwd=PROJECT, capture_output=True, text=True)
    (out / "execution.log").write_text(subprocess.list2cmdline(c) + "\n" + r.stdout + r.stderr) if out.exists() else None
    return r.returncode, time.perf_counter() - t


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not any(t in k.lower() for t in TIMING)}
    return [strip(v) for v in o] if isinstance(o, list) else o


def compare(a, b):
    bad = []
    for f in sorted(p.name for p in a.iterdir()):
        if f.endswith(".npz"):
            x, y = np.load(a / f), np.load(b / f)
            if x.files != y.files or not all(np.array_equal(x[k], y[k]) for k in x.files): bad.append(f)
        elif f.endswith(".csv") and ((a / f).stat().st_size < 5 or (b / f).stat().st_size < 5):
            if (a / f).read_bytes() != (b / f).read_bytes(): bad.append(f)
        elif f.endswith(".csv"):
            x, y = pd.read_csv(a / f), pd.read_csv(b / f); keep = [c for c in x.columns if not any(t in c.lower() for t in TIMING)]
            if list(x.columns) != list(y.columns) or not x[keep].equals(y[keep]): bad.append(f)
        elif f in ("metrics.json", "bundle.json", "sim_config.json", "protocol_checks.json"):
            if strip(json.loads((a / f).read_text())) != strip(json.loads((b / f).read_text())): bad.append(f)
    return bad


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 12; items, pairs = [], []
    for sc, arm in CFG:
        for seed in (42, 43):
            pa, pb = OUT / "dev_raw" / f"{sc}__{arm}__{seed}", OUT / "dev_cache" / f"{sc}__{arm}__{seed}"
            items += [(cmd(sc, arm, seed, "raw", "dev", pa), pa), (cmd(sc, arm, seed, "cache", "dev", pb), pb)]; pairs.append((pa, pb))
    for r in CONF_RERUN:
        sc, rest = r.split("/"); arm, seed = rest.rsplit("__seed", 1); pb = OUT / "confirm_cache" / rest
        items.append((cmd(sc, arm, int(seed), "cache", "confirm", pb), pb)); pairs.append((PROJECT / "runs/confirmation/runs" / r, pb))
    if "--compare-only" in sys.argv:
        prev = pd.read_csv(OUT / "timing.csv"); res = list(zip(prev.rc, prev.wall))
    else:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(run, items))
    timing = pd.DataFrame([dict(run=str(o.relative_to(OUT)), loader="raw" if "raw" in str(o) else "cache", rc=rc, wall=w) for (c, o), (rc, w) in zip(items, res)])
    timing.to_csv(OUT / "timing.csv", index=False)
    rep = [dict(a=str(a.relative_to(PROJECT)), b=str(b.relative_to(PROJECT)), mismatched_files=compare(a, b)) for a, b in pairs]
    summ = dict(pairs=len(rep), identical=sum(not r["mismatched_files"] for r in rep), failures=int((timing.rc != 0).sum()),
                wall_mean=timing.groupby("loader").wall.mean().round(2).to_dict(), details=rep)
    (OUT / "equivalence.json").write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "details"}))
    for r in rep:
        if r["mismatched_files"]: print(r)


if __name__ == "__main__":
    main()
