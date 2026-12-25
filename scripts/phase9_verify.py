"""Phase IX F4 independent verification (does not import phase9_run or fedopenid).

Per run: model.npz checksum against bundle.json; predictions recomputed from the raw arrays (own preprocessing and
forward pass, sklearn metrics); every endpoint compared with phase9_endpoints.json; confusion matrices saved.
Then every hypothesis test is recomputed with a separate implementation.
  .venv/Scripts/python scripts/phase9_verify.py --stage runs [--workers N] | --stage tests
"""
import argparse, glob, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score

PROJECT = Path(__file__).resolve().parents[1]; O = PROJECT / "runs/phase9/main"; V = O / "verify"
K = ["Benign", "DDoS", "DoS", "Mirai", "Recon"]; ATT = ["DDoS", "DoS", "Recon"]; SETS = ["primary_behaviour", "sens_concordant"]
GRID = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]
TOL = 1e-12
_F = {}


def frame(n):
    if n not in _F:
        f = pd.read_pickle(O / f"eval_{n}.pkl"); _F[n] = f
    return _F[n]


def verify_run(d):
    d = Path(d); out = V / "runs" / f"{d.parent.name}__{d.name}.json"
    if out.exists():
        return json.loads(out.read_text())["ok"]
    meta = json.loads((d / "bundle.json").read_text()); ok = hashlib.sha256((d / "model.npz").read_bytes()).hexdigest() == meta["model_npz_sha256"]
    z = np.load(d / "model.npz"); L = meta["n_param_arrays"]; W = [z[f"arr_{i}"] for i in range(L)]
    known = json.loads((d / "metrics.json").read_text())["known_classes"]; ep = json.loads((d / "phase9_endpoints.json").read_text())
    res = dict(run=str(d.relative_to(PROJECT)), checksum_ok=ok, sets={})
    for n in SETS:
        fr = frame(n); x = fr[meta["features"]].to_numpy(float)
        x = np.where(np.isfinite(x), x, np.nan); x = np.where(np.isnan(x), z["imputer"], x); a = (x - z["mean"]) / z["scale"]
        for i in range(0, L - 2, 2):
            a = np.maximum(a @ W[i] + W[i + 1], 0.0)
        pi = (a @ W[L - 2] + W[L - 1]).argmax(1); pred = np.array(known)[pi]; y = fr.fam.to_numpy()
        same_idx = bool(np.array_equal(pi, np.load(d / f"phase9_{n}_pred.npz")["pred"]))
        f = f1_score(y, pred, labels=K, average=None, zero_division=0); m = np.isin(y, ATT)
        fa = f1_score(y[m], pred[m], labels=ATT, average=None, zero_division=0)
        mine = dict(F1_all=f.mean(), F1_attack=fa.mean(), **{f"f1_{c}": f[i] for i, c in enumerate(K)})
        own = (fr.fam == fr.unit_family).to_numpy()
        acc = pd.Series(pred[own] == y[own]).groupby(fr.unit.to_numpy()[own]).mean()
        for u, v in acc.items():
            if not (u == "Benign" or u.startswith("Benign_Final")):
                mine[f"acc__{u}"] = v
        diff = max(abs(mine[k] - ep[n][k]) for k in mine); keys_ok = set(mine) == {k for k in ep[n] if k not in ("scenario", "arm", "seed")}
        cm = confusion_matrix(y, pred, labels=K)
        res["sets"][n] = dict(pred_identical=same_idx, max_abs_diff=float(diff), keys_match=keys_ok, confusion=cm.tolist())
        ok = ok and same_idx and diff <= TOL and keys_ok
    res["ok"] = bool(ok); out.write_text(json.dumps(res)); return res["ok"]


def prog(done, total, failed, t0):
    p = O / "progress"; p.mkdir(exist_ok=True, parents=True); tmp = p / "verify.json.tmp"
    tmp.write_text(json.dumps(dict(stage="verify", done=done, total=total, failed=failed, started=t0, updated=time.time(), free_gb=-1)))
    for _ in range(20):
        try:
            os.replace(tmp, p / "verify.json"); return
        except PermissionError:
            time.sleep(0.1)


def holm_stepdown(p):
    m = len(p); order = sorted(range(m), key=lambda i: p[i]); adj = [0.0] * m; prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * p[i])); adj[i] = prev
    return adj


def tests():
    """Separate implementation of the frozen tests; compared with scripts/phase9_analyse.py output."""
    spec = [("P1", "A5_V2", "A0_SC", "F1_all", GRID, .01), ("S1", "A1_Q", "A0_SC", "F1_all", GRID, .01), ("S2", "A3_C_GM", "A0_SC", "F1_all", GRID, .01),
            ("S3", "A5_V2", "A3_C_GM", "F1_all", GRID, 0), ("S4", "A3_C_GM", "A2_C_avg", "F1_all", GRID, 0), ("S5", "A5_V2", "A4_QC_avg", "F1_all", GRID, 0),
            ("S6", "A5_V2", "B1_GM_orig", "F1_all", GRID, -.01), ("S7", "A5_V2", "A0_SC", "F1_all", ["clean_K4_8x60"], -.01), ("S8", "A5_V2", "A0_SC", "F1_attack", GRID, .01)]
    out = {}
    for n in SETS:
        df = pd.read_csv(O / f"endpoints_{n}.csv"); ref = pd.read_csv(O / f"analysis_{n}/seed_level_results.csv").set_index("test")
        rows = []
        for t, a, b, met, scs, mg in spec:
            g = df[df.scenario.isin(scs)].groupby(["arm", "seed"])[met].mean().unstack(0)
            d = (g[a] - g[b]).to_numpy(); tt = stats.ttest_1samp(d - mg, 0.0, alternative="greater")
            rng = np.random.default_rng(12345); s = rng.integers(0, 2, size=(200_000, len(d))) * 2 - 1
            psf = (1 + ((s * (d - mg)).mean(1) >= (d - mg).mean()).sum()) / 200_001
            rows.append(dict(test=t, mean=d.mean(), p_t=tt.pvalue, p_sf=psf, ref_mean=ref.loc[t, "mean_diff"], ref_p_t=ref.loc[t, "p_t"], ref_p_sf=ref.loc[t, "p_signflip"]))
        r = pd.DataFrame(rows); f2 = r.test != "P1"
        r.loc[f2, "p_holm"] = holm_stepdown(list(np.maximum(r.loc[f2, "p_t"], r.loc[f2, "p_sf"])))
        r.loc[~f2, "p_holm"] = np.maximum(r.loc[~f2, "p_t"], r.loc[~f2, "p_sf"])
        r["reject"] = r.p_holm < .05; r["ref_reject"] = r.test.map(ref.reject)
        mc_se = np.sqrt(np.maximum(r.ref_p_sf * (1 - r.ref_p_sf), 1e-12) / 200_000)
        r["mean_ok"] = (r["mean"] - r.ref_mean).abs() < 1e-12; r["p_t_ok"] = (r.p_t - r.ref_p_t).abs() < 1e-9
        r["p_sf_ok_within_4se"] = (r.p_sf - r.ref_p_sf).abs() <= 4 * mc_se + 1e-5; r["decision_ok"] = r.reject == r.ref_reject
        cref = pd.read_csv(O / f"analysis_{n}/capture_level_results.csv").set_index("test")
        acc = [c for c in df if c.startswith("acc__")]; ga = df[df.scenario.isin(GRID)].groupby("arm")[acc].mean(); crow = []
        for t, a, b, mg in [("C1", "A5_V2", "A0_SC", 0), ("C2", "A5_V2", "A3_C_GM", 0), ("C3", "A5_V2", "B1_GM_orig", -.01)]:
            x = (ga.loc[a] - ga.loc[b]).dropna() - mg; crow.append(dict(test=t, n=len(x), p_w=stats.wilcoxon(x, alternative="greater").pvalue, ref=cref.loc[t, "p_wilcoxon"]))
        c = pd.DataFrame(crow); c["p_holm"] = holm_stepdown(list(c.p_w)); c["ref_holm"] = c.test.map(cref.p_holm); c["ok"] = (c.p_w - c.ref).abs() < 1e-12
        out[n] = dict(seed_level=r.to_dict("records"), capture_level=c.to_dict("records"),
                      all_ok=bool(r[["mean_ok", "p_t_ok", "p_sf_ok_within_4se", "decision_ok"]].all().all() and c.ok.all() and np.allclose(c.p_holm, c.ref_holm)))
    (V / "tests_verification.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({n: out[n]["all_ok"] for n in out}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["runs", "tests"], required=True); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); (V / "runs").mkdir(parents=True, exist_ok=True)
    if a.stage == "tests":
        return tests()
    ds = sorted(str(Path(p).parent) for p in glob.glob(str(O / "runs/*/*/phase9_endpoints.json")))
    t0 = time.time(); bad = 0; prog(0, len(ds), 0, t0)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(verify_run, d) for d in ds]), 1):
            bad += int(not f.result())
            if i % 10 == 0 or i == len(ds):
                prog(i, len(ds), bad, t0)
    print("verified", len(ds), "failures", bad)


if __name__ == "__main__":
    main()
