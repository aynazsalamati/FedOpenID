"""Phase II Section 6: controlled synthetic diagnostics of finding W-2 (reference capture by reversed updates).

The ORIGINAL algorithm is not modified. Part 1 replays the original consistency/weighting/clipping rule
(fedopenid.aggregation functions, unchanged) on controlled update vectors and compares six candidate
alternatives implemented ONLY inside this diagnostic. Part 2 runs the unchanged engine on the synthetic
CICIoT-like fixture with a sign-reversed client of varying scale.

    .venv\\Scripts\\python.exe scripts/phase2_w2_diagnostics.py --out runs/phase2/w2_diagnostics
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "tests"))
from fedopenid.aggregation import aggregation_weights_masked, c12, clip_factor, consistency  # noqa: E402

VARIANTS = ["original", "leave_one_out", "coord_median", "geometric_median", "robust_temporal", "norm_aware", "clip_before_median_radius"]
BETA_M, Q_MIN, XI, R = .9, .1, .2, 1.


def geomedian(V, iters=200, eps=1e-10):
    z = np.median(V, axis=0)
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(V - z, axis=1), eps); w = 1 / d
        z_new = (w[:, None] * V).sum(0) / w.sum()
        if np.linalg.norm(z_new - z) < 1e-12:
            break
        z = z_new
    return z


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if min(na, nb) > 1e-12 else 0.0


def simulate(variant, K, n_att, scale, noise, start, rounds, d, rng, honest_norm=.2):
    mu = rng.normal(size=d); mu *= honest_norm / np.linalg.norm(mu)
    ref = np.zeros(d); loo = np.zeros((K, d)); n = np.ones(K); mask = np.ones(K, bool)
    rec = []
    for t in range(rounds):
        U = mu + rng.normal(size=(K, d)) * noise * honest_norm / np.sqrt(d)
        att = np.arange(n_att) if t >= start else np.array([], int)
        U[att] *= -scale
        norms = np.linalg.norm(U, axis=1)
        if variant == "clip_before_median_radius":                         # clip to median norm BEFORE consistency
            rad = np.median(norms); U = U * np.minimum(1, rad / np.maximum(norms, 1e-12))[:, None]
        q = np.empty(K)
        for k in range(K):
            r_k = loo[k] if variant == "leave_one_out" else ref
            q[k] = consistency(U[k], r_k, Q_MIN)[0]
        if variant == "norm_aware":                                         # penalise norm outliers (both directions)
            med = np.median(norms); q = q * np.minimum(norms, med) / np.maximum(norms, med)
        w, pi = aggregation_weights_masked(n, np.ones(K), q, mask, "full", XI, 1.)
        cf = np.array([clip_factor(nk, "full", R) for nk in np.linalg.norm(U, axis=1)])
        Uc = U * cf[:, None]
        g = (w[:, None] * Uc).sum(0)
        # reference update (original: EMA of the applied aggregate, which includes every judged client)
        if variant in ("original", "norm_aware", "clip_before_median_radius"):
            ref = BETA_M * ref + c12(BETA_M) * g
        elif variant == "leave_one_out":
            for k in range(K):
                o = np.arange(K) != k; gk = (w[o, None] * Uc[o]).sum(0) / w[o].sum()
                loo[k] = BETA_M * loo[k] + c12(BETA_M) * gk
            ref = BETA_M * ref + c12(BETA_M) * g
        elif variant == "coord_median":
            ref = BETA_M * ref + c12(BETA_M) * np.median(Uc, axis=0)
        elif variant == "geometric_median":
            ref = BETA_M * ref + c12(BETA_M) * geomedian(Uc)
        elif variant == "robust_temporal":                                  # EMA of unit-norm per-client direction votes
            vote = (Uc / np.maximum(np.linalg.norm(Uc, axis=1), 1e-12)[:, None]).mean(0)
            ref = BETA_M * ref + c12(BETA_M) * vote * np.median(np.linalg.norm(Uc, axis=1))
        honest = np.setdiff1d(np.arange(K), att)
        rec.append(dict(round=t, attackers_active=len(att), attacker_weight=float(w[att].sum()), sample_count_share=float(pi[att].sum()),
                        attacker_q=float(q[att].mean()) if len(att) else np.nan, honest_q=float(q[honest].mean()),
                        cos_ref_true=cosine(ref, mu), cos_agg_true=cosine(g, mu),
                        clipped_fraction=float((cf < 1).mean()), mean_honest_pairwise_cos=float(np.mean([cosine(U[i], U[j]) for i, j in itertools.combinations(honest, 2)])) if len(honest) > 1 else np.nan))
    return pd.DataFrame(rec)


def part1(out, reps):
    grid = dict(K=[4, 10], n_att=[1, 2], scale=[0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0], noise=[0.5, 1.0, 2.0], start=[0, 3])
    rows = []
    for K, na, s, nz, st in itertools.product(*grid.values()):
        if na >= K / 2:
            continue
        for v in VARIANTS:
            for rep in range(reps):
                rng = np.random.default_rng([K, na, int(s * 10), int(nz * 10), st, rep])  # same stream for every variant
                df = simulate(v, K, na, s, nz, st, 8, 200, rng)
                late = df[df["round"] >= max(st, 4)]
                rows.append(dict(variant=v, K=K, n_attackers=na, attack_scale=s, honest_noise=nz, attack_start=st, rep=rep,
                                 attacker_weight_ratio=float((late.attacker_weight / late.sample_count_share).mean()),
                                 attacker_q_minus_honest_q=float((late.attacker_q - late.honest_q).mean()),
                                 cos_ref_true_final=float(df.cos_ref_true.iloc[-1]), cos_agg_true_late=float(late.cos_agg_true.mean()),
                                 reference_captured=bool(df.cos_ref_true.iloc[-1] < 0), attacker_upweighted=bool((late.attacker_weight > late.sample_count_share).mean() > .5),
                                 clipped_fraction=float(df.clipped_fraction.mean()), honest_pairwise_cos=float(df.mean_honest_pairwise_cos.mean())))
    res = pd.DataFrame(rows); res.to_csv(out / "w2_vector_grid_raw.csv", index=False)
    g = res.groupby(["variant", "K", "n_attackers", "attack_scale", "attack_start"]).agg(
        attacker_weight_ratio=("attacker_weight_ratio", "mean"), capture_rate=("reference_captured", "mean"),
        upweight_rate=("attacker_upweighted", "mean"), cos_agg_true=("cos_agg_true_late", "mean"),
        q_gap=("attacker_q_minus_honest_q", "mean")).reset_index()
    g.to_csv(out / "w2_vector_grid_summary.csv", index=False)
    return res, g


def part2(out):
    import conftest  # noqa: E402
    from fedopenid.data.ciciot2023 import DEV_ROLES, load_manifest_rows
    from fedopenid.schema import LabelMapping
    from fedopenid.simulation import SimConfig, run_simulation

    class F:
        def __init__(self, base): self.base = Path(base)
        def mktemp(self, name): p = self.base / name; p.mkdir(parents=True, exist_ok=True); return p
    tmp = tempfile.mkdtemp(dir=out)
    root, manifest = conftest.synthetic_ciciot.__wrapped__(F(tmp))
    dev = load_manifest_rows(root, manifest, conftest.SCHEMA, LabelMapping.load(), roles=DEV_ROLES)
    rows = []
    for s in [-0.3, -0.5, -1.0, -1.5, -2.0, -3.0, -5.0, 1.0]:
        for seed in range(3, 13):
            cfg = SimConfig(clients=4, rounds=5, steps=10, seed=seed, evaluation="development", scenario="noniid_drift", class_balance=True,
                            score_mode="softmax", allocation="dirichlet", repair="random_donor", update_scale=s)
            d = run_simulation(dev, conftest.SCHEMA.features, cfg, log=lambda m: None)["weight_diagnostics"]
            late = d[d["round"] >= 1]; bad, good = late[late.client == 0], late[late.client != 0]
            rows.append(dict(update_scale=s, seed=seed, attacker_norm=bad.update_norm_before_clip.mean(), honest_norm=good.update_norm_before_clip.mean(),
                             attacker_cos=bad.cosine_to_reference.mean(), honest_cos=good.cosine_to_reference.mean(),
                             attacker_consistency=bad.consistency.mean(), honest_consistency=good.consistency.mean(),
                             attacker_weight_over_sample_count=(bad.weight_applied / bad["weight_if_sample-count"]).mean(),
                             any_clipping=bool((d.clip_factor < 1).any())))
    e = pd.DataFrame(rows); e.to_csv(out / "w2_engine_synthetic_raw.csv", index=False)
    es = e.groupby("update_scale").mean(numeric_only=True).drop(columns="seed"); es.to_csv(out / "w2_engine_synthetic_summary.csv")
    return e, es


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args(); out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    _, g = part1(out, a.reps); _, es = part2(out)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(g[(g.K == 4) & (g.attack_start == 0)].pivot_table(index="attack_scale", columns="variant", values="upweight_rate").round(2))
        print(g[(g.K == 4) & (g.attack_start == 0)].pivot_table(index="attack_scale", columns="variant", values="cos_agg_true").round(2))
        print(es.round(3))


if __name__ == "__main__":
    main()
