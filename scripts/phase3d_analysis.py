"""Phase III-D analysis: frozen acceptance (P1-P3, CX, F), paired contrasts, independent recomputation (seed 42)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from phase3_analysis import signflip  # noqa: E402
from phase3b_analysis import holm  # noqa: E402

R = PROJECT / "runs/phase3d"
A = pd.read_csv(R / "partA.csv"); B = pd.read_csv(R / "partB.csv")
EP = ["E1_auroc", "E1_auroc_unseen_vs_seen", "E1_auroc_unk_vs_seen", "auroc_unk_vs_unseen", "E1_fpr_seen", "E1_tpr_unseen", "E1_tpr_unk", "E2_familiar_f1",
      "E2_familiar_coverage", "E3_coverage", "E3_selective_acc", "E4_unknown_misattribution", "E4_unknown_uncertain", "E5_benign_alarm", "E6_unseen_subtype_f1", "bf_tpr", "bf_misattribution"]


def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean() - h, x.mean() + h


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); lo, hi = ci(d)
    return dict(diff=d.mean(), ci_low=lo, ci_high=hi, signflip_p=signflip(d), wins=int((d > 0).sum()))


seedA = A.groupby(["config", "seed"])[EP].mean().reset_index()
aggA = seedA.groupby("config")[EP].mean()
foldA = A.groupby(["config", "fold"]).E1_auroc.mean().unstack().add_prefix("E1_auroc_fold_")
aggA = aggA.join(foldA); acc = {}
for cfg, x in aggA.iterrows():
    folds = [x[f"E1_auroc_fold_{f}"] for f in ["DDoS", "DoS", "Mirai", "Recon"]]
    p1 = bool(x.E1_auroc >= .85 and min(folds) >= .75 and x.E1_fpr_seen <= .10); p2 = bool(x.E2_familiar_f1 >= .80)
    p3 = bool(pd.notna(x.E3_selective_acc) and x.E3_selective_acc >= .70 and x.E3_coverage >= .25)
    acc[cfg] = dict(P1=p1, P2=p2, P3=p3, PASS=p1 and p2 and p3)
order = ["M0_base", "B0_base", "H1_base", "M0_ctx", "B0_ctx", "H1_ctx"]
reported = next((c for c in order if acc[c]["PASS"]), None)
# CX: context vs base
cx = []
for rep in ("M0", "B0", "H1"):
    b_ = seedA[seedA.config == f"{rep}_base"].set_index("seed"); c_ = seedA[seedA.config == f"{rep}_ctx"].set_index("seed")
    for m in ("E6_unseen_subtype_f1", "E1_auroc", "E3_selective_acc", "E2_familiar_f1"):
        cx.append(dict(representation=rep, metric=m, **paired(c_[m], b_[m])))
cx = pd.concat([holm(g) for _, g in pd.DataFrame(cx).groupby("metric")])
e6 = cx[cx.metric == "E6_unseen_subtype_f1"].set_index("representation"); e1 = cx[cx.metric == "E1_auroc"].set_index("representation")
cx_pass = sum(bool(e6.loc[r, "diff"] >= .05 and e6.loc[r, "ci_low"] > 0 and e1.loc[r, "diff"] >= -.02) for r in ("M0", "B0", "H1")) >= 2
# Part B
EB = [c for c in EP if c in B.columns] + ["known_macro_f1_closed_val"]
aggB = B.groupby("arm")[EB].mean(); conB = []
v2 = B[B.arm == "V2_primary"].set_index("seed")
for arm in ("V1_full", "SC_matched", "FedAvg", "Central"):
    o = B[B.arm == arm].set_index("seed")
    for m in ("E1_auroc", "E3_selective_acc", "E2_familiar_f1", "known_macro_f1_closed_val", "E3_coverage"):
        conB.append(dict(comparator=arm, metric=m, **paired(v2[m], o[m])))
conB = pd.concat([holm(g) for _, g in pd.DataFrame(conB).groupby("metric")])
F = all(conB[(conB.comparator == c) & (conB.metric == m)]["diff"].iloc[0] >= -.02 for c in ("FedAvg", "SC_matched") for m in ("E1_auroc", "E3_selective_acc"))
# independent recomputation (seed 42) from per-row outputs: own rank AUROC, own decisions
rows = pd.read_csv(R / "rows_seed42.csv.gz"); bad = 0
for (fold, cfg), g in rows.groupby(["fold", "config"]):
    tn, ta = g.tau_nov.iloc[0], g.tau_att.iloc[0]; st, v, u = (g[g.set == k] for k in ("seen_test", "val", "unk"))
    s = np.r_[st.s, v.s, u.s]; lab = np.r_[np.zeros(len(st)), np.ones(len(v) + len(u))]; rk = rankdata(s)
    au = (rk[lab == 1].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum()))
    nv = v.s > tn; at = nv & (v.conf >= ta); nu = u.s > tn
    mine = dict(E1_auroc=au, E1_fpr_seen=(st.s > tn).mean(), E3_coverage=at[nv].mean() if nv.any() else 0.,
                E4_unknown_misattribution=((~nu) | (nu & (u.conf >= ta))).mean())
    ref = A[(A.fold == fold) & (A.seed == 42) & (A.config == cfg)].iloc[0]
    bad += sum(abs(mine[k] - ref[k]) > 1e-9 for k in mine)
verify = dict(groups_checked=int(rows.groupby(["fold", "config"]).ngroups), mismatches=int(bad))
out = dict(acceptance=acc, reported_configuration=reported, CX_context_useful=bool(cx_pass), F_V2_not_worse_than_FedAvg_SC=bool(F), independent_verification=verify)
(R / "acceptance.json").write_text(json.dumps(out, indent=1)); cx.to_csv(R / "context_contrasts.csv", index=False); conB.to_csv(R / "federated_contrasts.csv", index=False)
res = pd.concat([aggA.reset_index().assign(part="A_LOFO_central", **{"unit": "config"}).rename(columns={"config": "candidate"}),
                 aggB.reset_index().assign(part="B_engine_checkpoints_G_8x60").rename(columns={"arm": "candidate"})], ignore_index=True)
for c in ("P1", "P2", "P3", "PASS"):
    res[c] = res.candidate.map(lambda k: acc.get(k, {}).get(c))
res["evidence_label"] = "DEVELOPMENT ONLY; part A LOFO pseudo-unknown families; part B in-sample seen proxy, BruteForce unknown"
res.round(4).to_csv(PROJECT / "PHASE3D_CANDIDATE_RESULTS.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(out, indent=1)); print(aggA[["E1_auroc", "E1_fpr_seen", "E1_tpr_unseen", "E1_tpr_unk", "E2_familiar_f1", "E3_coverage", "E3_selective_acc", "E4_unknown_misattribution", "E5_benign_alarm", "E6_unseen_subtype_f1"]].round(3).to_string())
print(foldA.round(3).to_string()); print(cx.round(3).to_string()); print(aggB.round(3).to_string()); print(conB.round(3).to_string())
