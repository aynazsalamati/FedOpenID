"""Phase IX F4 execution wrapper (execution-only; no numerical change).

Imports the frozen runner scripts/phase9_run.py unchanged (its hash is verified by load_plan) and calls its own
jobs / run_one / build_test / score_run. Adds only: memory-gated parallel scheduling, per-run incremental result files
(phase9_endpoints.json next to each run; existing files are kept and skipped), and a progress file for the monitor.
  .venv/Scripts/python scripts/phase9_exec.py --stage train|build_test|score|collect [--workers N] [--min-free-gb G]
"""
import argparse, importlib.util, json, os, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
spec = importlib.util.spec_from_file_location("phase9_run", PROJECT / "scripts/phase9_run.py")
R = importlib.util.module_from_spec(spec); sys.modules["phase9_run"] = R; spec.loader.exec_module(R)
O = PROJECT / "runs/phase9/main"; PROG = O / "progress"


def free_ram_gb():
    import ctypes
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong)]
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2 ** 30


def progress(stage, done, total, failed, t0, extra=None):
    PROG.mkdir(parents=True, exist_ok=True)
    tmp = PROG / f"{stage}.json.tmp"
    tmp.write_text(json.dumps(dict(stage=stage, done=done, total=total, failed=failed, started=t0, updated=time.time(),
                                   free_gb=round(free_ram_gb(), 2), **(extra or {}))))
    for _ in range(20):  # the monitor may hold the file open for a moment (Windows); progress is never fatal
        try:
            os.replace(tmp, PROG / f"{stage}.json"); return
        except PermissionError:
            time.sleep(0.1)


def gated(pool, fn, items, workers, min_free, stage, already=0, total=None, is_fail=lambda r: False, on_result=None):
    total = total or len(items) + already; t0 = time.time(); done, failed, i, pending = already, 0, 0, {}
    progress(stage, done, total, failed, t0)
    while i < len(items) or pending:
        while i < len(items) and len(pending) < workers and (not pending or free_ram_gb() >= min_free):
            pending[pool.submit(fn, items[i])] = i; i += 1
        fin, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
        for f in fin:
            pending.pop(f); r = f.result(); done += 1; failed += int(is_fail(r))
            if on_result:
                on_result(r)
        progress(stage, done, total, failed, t0)
    return failed


def score_one(args):
    d = args[0]; out = d / "phase9_endpoints.json"
    if out.exists():
        return 0
    rows = R.score_run(args); tmp = d / "phase9_endpoints.json.tmp"
    tmp.write_text(json.dumps(rows)); os.replace(tmp, out); return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["train", "build_test", "score", "collect"])
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--min-free-gb", type=float, default=2.0); a = ap.parse_args()
    P = R.load_plan("main"); M = P["execution"]["modes"]["main"]; O.mkdir(parents=True, exist_ok=True); js = R.jobs(P, "main")
    assert len(js) == 4480
    if a.stage == "train":
        todo = [j for j in js if not (j[0] / "metrics.json").exists()]
        with open(O / "COMMANDS.txt", "a", encoding="utf8") as fh:
            fh.writelines(R.subprocess.list2cmdline(c) + "\n" for _, c in todo)
        fails = []
        with ThreadPoolExecutor(a.workers) as ex:
            gated(ex, R.run_one, todo, a.workers, a.min_free_gb, "train", already=len(js) - len(todo), total=len(js),
                  is_fail=lambda r: r[1] != 0, on_result=lambda r: fails.append(str(r[0])) if r[1] else None)
        (O / "FAILURES.json").write_text(json.dumps(fails, indent=1)); print("train failures", len(fails))
    elif a.stage == "build_test":
        t0 = time.time(); progress("build_test", 0, 1, 0, t0)
        if not all((O / f"eval_{n}.pkl").exists() for n in M["eval_manifests"]):
            R.build_test(P, M)
        progress("build_test", 1, 1, 0, t0)
    elif a.stage == "score":
        frames = {n: str(O / f"eval_{n}.pkl") for n in M["eval_manifests"]}
        ev = [(d, d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1]), frames) for d, _ in js
              if (d / "metrics.json").exists() and all(v for v in json.loads((d / "protocol_checks.json").read_text()).values() if isinstance(v, bool))]
        todo = [e for e in ev if not (e[0] / "phase9_endpoints.json").exists()]
        with ProcessPoolExecutor(a.workers) as ex:
            gated(ex, score_one, todo, a.workers, a.min_free_gb, "score", already=len(ev) - len(todo), total=len(js))
    else:  # collect the per-run files into the runner's endpoint tables (same columns as phase9_run.py)
        import pandas as pd
        rows = {n: [] for n in M["eval_manifests"]}
        for d, _ in js:
            f = d / "phase9_endpoints.json"
            if f.exists():
                for n, r in json.loads(f.read_text()).items():
                    rows[n].append(r)
        for n, rr in rows.items():
            pd.DataFrame(rr).to_csv(O / f"endpoints_{n}.csv", index=False); print(n, len(rr))


if __name__ == "__main__":
    main()
