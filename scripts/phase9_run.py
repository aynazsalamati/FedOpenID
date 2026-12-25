"""Phase IX runner: train (frozen engine, existing flags only), build evaluation frames, score F1_all / F1_attack / per-capture.

  --mode rehearsal : CICIoT2023 development data only (seeds 42, 43; validation-role stand-in sets). Not evidence.
  --mode main      : F4. Locked unless configs/PHASE9_F4_APPROVAL.json names the frozen plan hash.
  --step train | build_test | score | all
Every code and data hash listed in PHASE9_PLAN.json["freeze"] is verified before anything runs.
"""
from __future__ import annotations
import argparse, gzip, hashlib, io, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
PY = sys.executable; PLAN_F = PROJECT / "PHASE9_PLAN.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
K = ["Benign", "DDoS", "DoS", "Mirai", "Recon"]; ATT = ["DDoS", "DoS", "Recon"]


def load_plan(mode):
    frozen = (PROJECT / "PHASE9_PLAN.json.sha256").read_text().split()[0]
    if sha(PLAN_F) != frozen:
        raise SystemExit("plan hash mismatch")
    P = json.loads(PLAN_F.read_text())
    for f, h in {**P["freeze"]["code_sha256"], **P["freeze"]["data_sha256"]}.items():
        if sha(PROJECT / f) != h:
            raise SystemExit(f"hash mismatch: {f}")
    if mode == "main":
        a = PROJECT / "configs/PHASE9_F4_APPROVAL.json"
        if not a.exists() or json.loads(a.read_text()).get("plan_sha256") != frozen:
            raise SystemExit("F4 LOCKED: no approval file matching the frozen plan hash")
    return P


def jobs(P, mode):
    E = P["execution"]; M = E["modes"][mode]; f = E["fixed_config"]; out = []
    for sc, s in E["scenarios"].items():
        for arm, flags in E["arms"].items():
            for seed in M["seeds"]:
                d = PROJECT / M["output_dir"] / "runs" / sc / f"{arm}__seed{seed}"
                cmd = [PY, "scripts/train_federated.py", *E["data_args"], "--seed", str(seed), "--clients", str(s["clients"]),
                       "--rounds", str(s["rounds"]), "--steps", str(s["steps"]), "--rho", str(f["rho"]), "--scenario", f["scenario"],
                       "--class-balance", "--hidden", *map(str, f["hidden"]), "--xi", str(f["xi"]), "--exponent", str(f["exponent"]),
                       "--score-mode", f["score_mode"], "--out", str(d)]
                out.append((d, cmd + s["flags"] + flags))
    return out


def run_one(item):
    d, cmd = item
    if (d / "metrics.json").exists():
        return d, 0
    rc = 1
    for _ in range(2):  # one rerun on failure
        d.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True); rc = r.returncode
        (d / "execution.log").write_text(subprocess.list2cmdline(cmd) + f"\n\nwall {time.perf_counter() - t0:.2f}s\n\n" + r.stdout + r.stderr, encoding="utf8")
        if rc == 0:
            break
    return d, rc


def _read_feats(args):
    f, ids, cols = args
    d = pd.read_csv(f, usecols=["record_id"] + cols)
    return d[d.record_id.isin(ids)]


def build_test(P, M):
    """F4 only: feature values of the frozen CIC IIoT 2025 sample records (the only read of target feature values)."""
    feats = json.loads((PROJECT / P["execution"]["schema"]).read_text())["features"]
    files = sorted((PROJECT / "data/external/IoT-PRISM_v1.3/x_iiot2025/iiot2025").glob("iiot2025_v13_part0*.csv.gz"))
    for name, rel in M["eval_manifests"].items():
        s = pd.read_csv(PROJECT / rel); ids = set(s.record_id)
        with ProcessPoolExecutor(7) as ex:
            X = pd.concat(ex.map(_read_feats, [(f, ids, feats) for f in files]), ignore_index=True)
        assert X.record_id.is_unique and len(X) == len(s)
        fr = s.merge(X, on="record_id", how="left", validate="one_to_one")
        fr = fr.assign(unit=fr.capture, unit_family=fr.capture.map(capfam25))
        fr.to_pickle(PROJECT / M["output_dir"] / f"eval_{name}.pkl", protocol=5)


def capfam25(c):
    for p, f in (("Benign", "Benign"), ("DDOS-", "DDoS"), ("DOS-", "DoS"), ("MALWARE-MIRAI-", "Mirai"), ("RECON-", "Recon")):
        if c.startswith(p):
            return f
    return None


def f1_macro(y, p, labels):
    out = {}
    for c in labels:
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        out[c] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return out


_FR = {}


def score_run(args):
    d, sc, arm, seed, frames = args
    from fedopenid.artifacts import Bundle
    from fedopenid.model import forward
    b = Bundle(d); known = json.loads((d / "metrics.json").read_text())["known_classes"]; rows = {}
    for name, path in frames.items():
        if name not in _FR:
            _FR[name] = pd.read_pickle(path)
        fr = _FR[name]; y = fr.fam.to_numpy()
        pi = forward(b.params, b.pre.transform_numpy(fr))[1].argmax(1); pred = np.array(known)[pi]
        f = f1_macro(y, pred, K); m = np.isin(y, ATT); fa = f1_macro(y[m], pred[m], ATT)
        r = dict(scenario=sc, arm=arm, seed=seed, F1_all=float(np.mean([f[c] for c in K])), F1_attack=float(np.mean([fa[c] for c in ATT])),
                 **{f"f1_{c}": f[c] for c in K})
        own = fr.fam.to_numpy() == fr.unit_family.to_numpy()
        for u, g in pd.DataFrame(dict(u=fr.unit[own], ok=(pred[own] == y[own]))).groupby("u"):
            if capfam25(u) != "Benign" and not u.startswith("Benign_Final"):
                r[f"acc__{u}"] = float(g.ok.mean())
        rows[name] = r
        np.savez_compressed(d / f"phase9_{name}_pred.npz", pred=pi.astype(np.int8))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["rehearsal", "main"], required=True)
    ap.add_argument("--step", choices=["train", "build_test", "score", "all"], default="all")
    ap.add_argument("--train-workers", type=int, default=8); ap.add_argument("--score-workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="restrict to these run directories (reproducibility checks)")
    a = ap.parse_args(); P = load_plan(a.mode); M = P["execution"]["modes"][a.mode]
    O = PROJECT / M["output_dir"]; O.mkdir(parents=True, exist_ok=True); js = jobs(P, a.mode); t0 = time.perf_counter()
    if a.only:
        js = [j for j in js if str(j[0].relative_to(PROJECT)).replace("\\", "/") in a.only]
    if a.step in ("train", "all"):
        with open(O / "COMMANDS.txt", "a", encoding="utf8") as fh:
            fh.writelines(subprocess.list2cmdline(c) + "\n" for _, c in js)
        with ThreadPoolExecutor(a.train_workers) as ex:
            res = list(ex.map(run_one, js))
        (O / "FAILURES.json").write_text(json.dumps([str(d) for d, rc in res if rc], indent=1))
        print("runs", len(res), "failures", sum(rc != 0 for _, rc in res), f"train wall {time.perf_counter() - t0:.0f}s", flush=True)
    if a.step in ("build_test", "all") and a.mode == "main":
        build_test(P, M)
    if a.step in ("score", "all"):
        frames = {n: str(PROJECT / M["output_dir"] / f"eval_{n}.pkl") if a.mode == "main" else str(PROJECT / p)
                  for n, p in M["eval_frames"].items()}
        ev = [(d, d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1]), frames) for d, _ in js
              if (d / "metrics.json").exists() and all(v for v in json.loads((d / "protocol_checks.json").read_text()).values() if isinstance(v, bool))]
        t1 = time.perf_counter()
        with ProcessPoolExecutor(a.score_workers) as ex:
            res = list(ex.map(score_run, ev, chunksize=4))
        for n in frames:
            pd.DataFrame([r[n] for r in res]).to_csv(O / f"endpoints_{n}.csv", index=False)
        print("scored", len(res), "of", len(js), f"score wall {time.perf_counter() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
