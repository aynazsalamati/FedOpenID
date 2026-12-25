"""Phase II 2B: why does maximum-softmax rank unknowns below known rows? (development data only)

For each frozen run: reload the bundle, rebuild standardized inputs of the evaluated rows from the verified
development cache, re-derive probabilities/scores and check they equal predictions.csv, then report per-family
score distributions, per-family AUROC (unknown family vs each known family), logit/feature-norm statistics and
direction sanity checks. Nothing is refitted, recalibrated or reversed.

    .venv\\Scripts\\python.exe scripts/phase2_score_diagnostics.py RUN [RUN ...] --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fedopenid.artifacts import Bundle  # noqa: E402
from fedopenid.data.ciciot2023 import load_verified_cache  # noqa: E402
from fedopenid.model import activations, forward  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402

CACHE = PROJECT / "data_manifests/ciciot2023_dev_cache"; MANIFEST = PROJECT / "data_manifests/ciciot2023_file_pilot/manifest.csv"


def q(x, p):
    return float(np.quantile(x, p))


def analyse(run: Path, data: pd.DataFrame):
    b = Bundle(run); pred = pd.read_csv(run / "predictions.csv")
    key = pd.MultiIndex.from_frame(data[["_source", "_row"]]); pk = pd.MultiIndex.from_frame(pred[["_source", "_row"]])
    rows = data.iloc[key.get_indexer(pk)].reset_index(drop=True)
    assert (rows["_family"].to_numpy() == pred["_family"].to_numpy()).all()
    X = b.pre.transform_numpy(rows)
    h, prob = forward(b.params, X)
    logits = h @ b.params[-2] + b.params[-1]
    stored = pred[[f"prob_{c}" for c in b.known]].to_numpy()
    reload_max_abs = float(np.abs(prob - stored).max())
    soft = 1 - prob.max(1); proto = pred["score"].to_numpy()
    unk = pred["is_unknown"].to_numpy(bool)
    out = dict(run=str(run), reload_prob_max_abs_diff=reload_max_abs,
               auroc_softmax=float(roc_auc_score(unk, soft)), auroc_prototype=float(roc_auc_score(unk, proto)),
               direction_check_softmax=float(roc_auc_score(unk, -soft)),  # must equal 1 - auroc_softmax
               spearman_input_norm_vs_maxprob=float(spearmanr(np.linalg.norm(X, axis=1), prob.max(1)).statistic))
    fam = pred["_family"].to_numpy(); xn = np.linalg.norm(X, axis=1); hn = np.linalg.norm(h, axis=1); ml = logits.max(1)
    per = []
    for f in sorted(set(fam)):
        m = fam == f
        pc = pd.Series(np.array(b.known)[prob[m].argmax(1)]).value_counts(normalize=True)
        per.append(dict(run=run.name, family=f, unknown=bool(unk[m][0]), n=int(m.sum()),
                        softmax_mean=float(soft[m].mean()), softmax_median=q(soft[m], .5), softmax_q05=q(soft[m], .05), softmax_q95=q(soft[m], .95),
                        frac_maxprob_above_0_99=float((prob[m].max(1) > .99).mean()),
                        proto_median=q(proto[m], .5), max_logit_median=q(ml[m], .5),
                        input_norm_median=q(xn[m], .5), hidden_norm_median=q(hn[m], .5),
                        predicted_as=json.dumps({k: round(float(v), 3) for k, v in pc.items()})))
    pairs = []
    for f in sorted(set(fam[~unk])):
        sel = (fam == f) | unk
        pairs.append(dict(run=run.name, known_family=f,
                          auroc_softmax_unknown_vs_family=float(roc_auc_score(unk[sel], soft[sel])),
                          auroc_proto_unknown_vs_family=float(roc_auc_score(unk[sel], proto[sel]))))
    # calibration consistency: per-client thresholds reproduce the stored rejections
    cal = pd.read_csv(run / "calibration_scores.csv")
    out["calibration_rows_all_known"] = bool(cal["_family"].isin(b.known).all())
    out["stored_rejections_equal_score_gt_threshold"] = bool((pred["rejected"] == (pred["score"] > pred["threshold"])).all())
    return out, per, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = load_verified_cache(CACHE, MANIFEST, FeatureSchema.load(), LabelMapping.load())
    summ, per, pairs = [], [], []
    for r in a.runs:
        s, p, pr = analyse(Path(r), data); summ.append(s); per += p; pairs += pr
    pd.DataFrame(summ).to_csv(out / "score_summary.csv", index=False)
    pd.DataFrame(per).to_csv(out / "score_by_family.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "auroc_unknown_vs_each_known_family.csv", index=False)
    print(pd.DataFrame(summ).to_string())


if __name__ == "__main__":
    main()
