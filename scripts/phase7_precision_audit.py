"""Phase VII audit of novelty-score storage precision. Read-only: existing endpoints, hypotheses and runs are not modified.
The runner thresholds float64 normalized scores (novel iff score_norm > 1); external_<mode>_rows.npz stores float32. Rows whose
float64 score lies in (1, 1 + ~6e-8] are stored as exactly 1.0f, so a recomputation from the npz cannot tell whether they were novel.
For every pipeline run this script counts those tie rows per family, bounds every novelty endpoint (ties not novel = lower bound,
ties novel = upper bound; the runner's float64 value must lie inside), and re-runs X4/X5 and the Holm family at both bounds.
    .venv/Scripts/python.exe scripts/phase7_precision_audit.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT / "scripts"))
import phase4_confirmation as pc  # noqa: E402  (pc.analyse is the pre-registered analysis)
O = PROJECT / "runs/phase7/precision"; O.mkdir(parents=True, exist_ok=True)
P = json.loads((PROJECT / "EXTERNAL_EVALUATION_PLAN.json").read_text())
ext = pd.read_pickle(PROJECT / P["modes"]["external"]["ext_cache"]).sort_values("_order").reset_index(drop=True); FAM = ext._family.to_numpy()
rows, bounds = [], {}
for mode in ("external", "external_sens"):
    M = P["modes"][mode]; ep = pd.read_csv(PROJECT / M["output_dir"] / "endpoints_per_run.csv")
    for _, r in ep[ep.scenario.isin(P["pipeline_scenarios"])].iterrows():
        d = PROJECT / r.run; z = np.load(d / f"external_{mode}_rows.npz"); known = json.loads((d / "metrics.json").read_text())["known_classes"]
        kn = np.isin(FAM, known); b = dict(analysis=mode, scenario=r.scenario, arm=r.arm, seed=r.seed, run=r.run)
        for k in ("F", "R"):
            s = z[f"{k}_score_norm"]; tie = s == np.float32(1.0); nov = s > 1
            b[f"{k}_tie_rows_total"] = int(tie.sum())
            groups = {"tpr_novel": FAM == M["novel_family"], "tpr_secondary": FAM == M["secondary_novel_family"], "fpr_known_ext": kn}
            groups.update({f"novel_rate_{f}": FAM == f for f in sorted(set(FAM[kn]))})
            for name, g in groups.items():
                lo, hi, rv = nov[g].mean(), (nov | tie)[g].mean(), r[f"{k}_{name}"]
                b.update({f"{k}_{name}_ties": int(tie[g].sum()), f"{k}_{name}_lower": lo, f"{k}_{name}_upper": hi, f"{k}_{name}_runner": rv,
                          f"{k}_{name}_runner_within_bounds": bool(lo - 1e-12 <= rv <= hi + 1e-12)})
            fams = sorted(set(FAM[kn]))
            b[f"{k}_fpr_known_ext_macro_lower"] = np.mean([nov[FAM == f].mean() for f in fams]); b[f"{k}_fpr_known_ext_macro_upper"] = np.mean([(nov | tie)[FAM == f].mean() for f in fams])
        rows.append(b)
B = pd.DataFrame(rows); B.to_csv(O / "novelty_tie_bounds_per_run.csv", index=False)

# hypothesis re-analysis at both bounds (only X4/X5 use novelty endpoints; X1-X3 use closed-set F1, unaffected)
res = {}
for mode in ("external", "external_sens"):
    M = P["modes"][mode]; ep = pd.read_csv(PROJECT / M["output_dir"] / "endpoints_per_run.csv"); base = pc.analyse(P, mode, ep)
    out = {"runner": base.set_index("hypothesis")[["estimate", "p_holm", "reject_H0_at_0.05"]].to_dict("index")}
    for bound in ("lower", "upper"):
        e2 = ep.copy(); sub = B[B.analysis == mode].set_index("run")
        for c in ("F_tpr_novel", "F_fpr_known_ext"):
            m = e2.run.isin(sub.index); e2.loc[m, c] = e2.loc[m, "run"].map(sub[f"{c}_{bound}"])
        out[bound] = pc.analyse(P, mode, e2).set_index("hypothesis")[["estimate", "p_holm", "reject_H0_at_0.05"]].to_dict("index")
    res[mode] = out
tie_cols = [c for c in B.columns if c.endswith("_ties")]
summary = dict(pipeline_runs=len(B), runs_with_any_tie={m: int((B[B.analysis == m][["F_tie_rows_total", "R_tie_rows_total"]].sum(1) > 0).sum()) for m in B.analysis.unique()},
               total_tie_rows={m: B[B.analysis == m][["F_tie_rows_total", "R_tie_rows_total"]].sum().astype(int).to_dict() for m in B.analysis.unique()},
               max_tie_rows_single_run=int(B[["F_tie_rows_total", "R_tie_rows_total"]].max().max()),
               runner_within_bounds_all=bool(B[[c for c in B.columns if c.endswith("_within_bounds")]].all().all()),
               max_endpoint_bound_width={c[:-5]: float((B[c[:-4] + "upper"] - B[c[:-4] + "lower"]).max()) for c in B.columns if c.endswith("_ties")},
               hypotheses=res,
               decisions_unchanged=all(res[m][b][h]["reject_H0_at_0.05"] == res[m]["runner"][h]["reject_H0_at_0.05"] for m in res for b in ("lower", "upper") for h in res[m]["runner"]))
(O / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))); print(json.dumps({k: v for k, v in summary.items() if k != "hypotheses"}, indent=1, default=str))
for m in res:
    print(m, {b: {h: (round(v["estimate"], 6), v["reject_H0_at_0.05"]) for h, v in res[m][b].items() if h in ("X4", "X5")} for b in res[m]})
