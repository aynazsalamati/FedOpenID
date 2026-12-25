"""Read-only progress monitor for the Phase VI external analyses (primary 26 features, sensitivity 34 features). Writes nothing.
Progress comes only from verified outputs on disk: a run counts as trained when metrics.json exists and every boolean engine protocol
check is true, as failed when its execution.log exists but the checks fail or are missing after its process ended (listed in
FAILURES.json), and as scored when its external_<mode>_rows.npz exists.
    .venv\\Scripts\\python.exe scripts/phase6_monitor.py            (refresh every 5 s; Ctrl+C to stop)
    .venv\\Scripts\\python.exe scripts/phase6_monitor.py --once"""
import argparse, ctypes, json, os, time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
A = [("Primary (26 features)", "external", "runs/external", 1760), ("Sensitivity (34 features)", "external_sens", "runs/external_sens", 480)]


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong)]


def ram():
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.tot / 2 ** 30, m.avail / 2 ** 30


def cpu_times():
    i, k, u = (ctypes.c_ulonglong() for _ in range(3)); ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    return i.value, k.value + u.value


def fmt(sec):
    if sec is None:
        return "   --   "
    sec = int(sec); return f"{sec // 3600:d}h{sec % 3600 // 60:02d}m{sec % 60:02d}s"


def ok(d):
    try:
        return all(v for v in json.loads((d / "protocol_checks.json").read_text()).values() if isinstance(v, bool))
    except Exception:
        return False


def rate(ts):  # items per second over the most recent 50 completions
    ts = sorted(ts)[-50:]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0


def analyse(mode, out, total, now):
    o = PROJECT / out; r = o / "runs"; s = dict(total=total)
    runs = [p.parent for p in r.rglob("execution.log")] if r.exists() else []
    trained = [d for d in runs if (d / "metrics.json").exists() and ok(d)]
    fails = json.loads((o / "FAILURES.json").read_text()) if (o / "FAILURES.json").exists() else []
    scored = [d / f"external_{mode}_rows.npz" for d in trained if (d / f"external_{mode}_rows.npz").exists()]
    start = (o / "COMMANDS.txt").stat().st_mtime if (o / "COMMANDS.txt").exists() else None
    t_tr = [(d / "metrics.json").stat().st_mtime for d in trained]; t_sc = [p.stat().st_mtime for p in scored]
    n_tr, n_sc, n_target = len(trained), len(scored), total - len(fails)
    if (o / "primary_hypotheses.csv").exists():
        stage = "COMPLETE (analysed)"
    elif (o / "endpoints_per_run.csv").exists():
        stage = "analysing"
    elif (o / "FAILURES.json").exists():
        stage = "scoring"
    elif runs:
        stage = "training"
    else:
        stage = "waiting"
    r_tr, r_sc = rate(t_tr), rate(t_sc)
    # remaining work in seconds: training at its recent rate, then scoring at its recent rate (ETA unknown until a rate is observed)
    eta_tr = (total - n_tr - len(fails)) / r_tr if r_tr and n_tr + len(fails) < total else (0 if n_tr + len(fails) >= total else None)
    eta_sc = (n_target - n_sc) / r_sc if r_sc else (0 if n_sc >= n_target and stage != "training" else None)
    eta = None if stage == "waiting" else 0 if stage.startswith("COMPLETE") else (None if eta_tr is None or (eta_sc is None) else eta_tr + eta_sc)
    prog = 100 * (n_tr + n_sc + (1 if stage.startswith("COMPLETE") else 0)) / (2 * total + 1)
    s.update(stage=stage, n_tr=n_tr, n_sc=n_sc, fails=len(fails), r_tr=r_tr * 60, r_sc=r_sc * 60, elapsed=(now - start) if start else None, eta=eta, prog=prog,
             rem_tr=total - n_tr - len(fails), rem_sc=max(n_target - n_sc, 0))
    return s


ap = argparse.ArgumentParser(); ap.add_argument("--once", action="store_true"); a = ap.parse_args()
prev = cpu_times(); time.sleep(0.5)
while True:
    now = time.time(); cur = cpu_times(); di, dt = cur[0] - prev[0], cur[1] - prev[1]; prev = cur
    cpu = 100 * (1 - di / dt) if dt else 0.0; tot, av = ram(); S = []
    lines = [time.strftime("%Y-%m-%d %H:%M:%S") + f"   CPU {cpu:5.1f}%   RAM used {tot - av:5.1f} / {tot:4.1f} GB (free {av:4.1f} GB)", ""]
    for name, mode, out, total in A:
        s = analyse(mode, out, total, now); S.append(s)
        lines += [f"{name}  [{s['stage']}]",
                  f"   training : {s['n_tr']:5d} done  {s['rem_tr']:5d} remaining   {s['r_tr']:6.1f} runs/min",
                  f"   scoring  : {s['n_sc']:5d} done  {s['rem_sc']:5d} remaining   {s['r_sc']:6.1f} runs/min",
                  f"   failed   : {s['fails']:5d}    progress {s['prog']:5.1f}%    elapsed {fmt(s['elapsed'])}    ETA {fmt(s['eta'])}", ""]
    done = sum(s["n_tr"] + s["n_sc"] for s in S); allw = sum(2 * s["total"] for s in S); etas = [s["eta"] for s in S]
    eta = None if any(e is None for e in etas) else max(etas)  # the analyses run concurrently: completion = the later one
    lines.append(f"Combined: {100 * done / allw:5.1f}% of {allw} train+score tasks   estimated completion: "
                 + (time.strftime("%H:%M", time.localtime(now + eta)) + f" (in {fmt(eta)})" if eta is not None else "unknown (no rate observed yet)"))
    if not a.once:
        os.system("cls" if os.name == "nt" else "clear")
    print("\n".join(lines), flush=True)
    if a.once:
        break
    time.sleep(5)
