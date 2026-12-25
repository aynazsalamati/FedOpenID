"""Phase III-C analysis: frozen acceptance criteria A1-A5, paired seed-level contrasts vs B0 (Holm), H_norm test.

    .venv\\Scripts\\python.exe scripts/phase3c_analysis.py  -> PHASE3C_REPRESENTATION_RESULTS.csv, runs/phase3c/{contrasts.csv,acceptance.json}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from phase3_analysis import signflip  # noqa: E402
from phase3b_analysis import holm  # noqa: E402

r = pd.read_csv(PROJECT / "runs/phase3c/results.csv")
M = ["auroc_family", "auprc_family", "auroc_family_vs_seen", "auroc_unseen_vs_seen", "auroc_bf", "f1_unseen_subtype", "f1_seen_subtype",
     "recall_family", "frr_unseen", "frr_seen", "recall_bf", "benign_false_alarm", "train_seconds"]


def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean() - h, x.mean() + h


seed = r.groupby(["method", "score", "seed"])[M].mean().reset_index()          # fold-averaged per seed
agg = seed.groupby(["method", "score"])[M].mean()
for m in ("auroc_family", "f1_unseen_subtype"):
    agg[f"{m}_ci_low"], agg[f"{m}_ci_high"] = zip(*[ci(g[m]) for _, g in seed.groupby(["method", "score"])])
fold = r.groupby(["method", "score", "fold"]).auroc_family.mean().unstack()
agg = agg.join(fold.add_prefix("auroc_family_fold_")).reset_index()
agg["primary"] = agg.apply(lambda x: x.score == ("knn10" if x.method == "M0_input_knn" else "proto_dist"), axis=1)
# contrasts vs B0 on the primary score (seed-level, fold-averaged)
b0 = seed[(seed.method == "B0_family_ce") & (seed.score == "proto_dist")].set_index("seed")
con = []
for meth in ["B1_family_supcon", "H1_hier_ce", "H2_proto_subtype_holdout", "H3_proto_subtype_holdout_oe", "M0_input_knn"]:
    sc = "knn10" if meth == "M0_input_knn" else "proto_dist"; s = seed[(seed.method == meth) & (seed.score == sc)].set_index("seed")
    for met in ("auroc_family", "f1_unseen_subtype"):
        d = (s[met] - b0[met]).to_numpy(); lo, hi = ci(d)
        con.append(dict(method=meth, metric=met, diff=d.mean(), ci_low=lo, ci_high=hi, dz=d.mean() / d.std(ddof=1), signflip_p=signflip(d), wins=int((d > 0).sum())))
con = pd.concat([holm(g) for _, g in pd.DataFrame(con).groupby("metric")])
con.to_csv(PROJECT / "runs/phase3c/contrasts.csv", index=False)
acc = {}
b0f1 = agg[(agg.method == "B0_family_ce") & agg.primary].f1_unseen_subtype.iloc[0]
for _, x in agg[agg.primary].iterrows():
    folds = [x[f"auroc_family_fold_{f}"] for f in ["DDoS", "DoS", "Mirai", "Recon"]]
    c = con[(con.method == x.method) & (con.metric == "auroc_family")]
    acc[x.method] = dict(A1=bool(x.auroc_family >= .70 and sum(v >= .60 for v in folds) >= 3),
                         A2=bool(len(c) and c["diff"].iloc[0] >= .05 and c.ci_low.iloc[0] > 0) if x.method != "B0_family_ce" else None,
                         A3=bool(x.f1_unseen_subtype >= b0f1 - .02), A4=bool(x.recall_family >= .30 and x.frr_unseen <= .15), A5=bool(x.auroc_bf >= .5),
                         auroc_family=round(x.auroc_family, 3), folds=[round(v, 3) for v in folds])
    acc[x.method]["ACCEPTED"] = all(acc[x.method][k] for k in ("A1", "A2", "A3", "A4", "A5") if acc[x.method][k] is not None) and x.method != "B0_family_ce"
hn = seed[(seed.method == "B0_family_ce") & (seed.score == "emb_norm")].auroc_family
acc["H_norm"] = dict(mean=round(hn.mean(), 3), ci=[round(v, 3) for v in ci(hn)],
                     folds=r[(r.method == "B0_family_ce") & (r.score == "emb_norm")].groupby("fold").auroc_family.mean().round(3).to_dict(),
                     supported_by_frozen_threshold=bool(hn.mean() >= .60))
(PROJECT / "runs/phase3c/acceptance.json").write_text(json.dumps(acc, indent=1))
agg["evidence_label"] = "DEVELOPMENT ONLY; LOFO pseudo-unknown families + BruteForce; central representation feasibility"
agg.round(4).to_csv(PROJECT / "PHASE3C_REPRESENTATION_RESULTS.csv", index=False)
print(json.dumps(acc, indent=1)); print(con.round(3).to_string())
