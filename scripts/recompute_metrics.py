"""Independently recompute metrics from a predictions.csv (no fedopenid/sklearn metric code is used).

AUROC is computed from average ranks (Mann-Whitney U); macro-F1 from explicit per-class counts; AUPRC as\nstep-wise average precision with tie blocks; FPR95 with the order-statistic rule. Definitions: docs/METRICS.md.
Compares against metrics.json and exits non-zero on any disagreement > 1e-9.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auroc(pos_mask, score):
    r = rankdata(score)  # average ranks for ties
    n1 = pos_mask.sum(); n0 = len(score) - n1
    return float((r[pos_mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro_f1(true, pred, classes):
    f = []
    for c in classes:
        tp = np.sum((true == c) & (pred == c)); fp = np.sum((true != c) & (pred == c)); fn = np.sum((true == c) & (pred != c))
        f.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def average_precision(pos_mask, score):
    """Step-wise AP: sum over distinct thresholds (descending) of (R_n - R_{n-1}) * P_n; ties form one threshold."""
    order = np.argsort(-score, kind="mergesort"); s = score[order]; y = pos_mask[order].astype(float)
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]   # last index of each tie block
    tp = np.cumsum(y)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def recompute(pred: pd.DataFrame, known):
    unk = pred["is_unknown"].astype(bool).to_numpy(); kn = ~unk
    fam = pred["_family"].astype(str).to_numpy(); pk = pred["predicted_known"].astype(str).to_numpy()
    rej = pred["rejected"].astype(bool).to_numpy(); s = pred["score"].to_numpy(float)
    final = np.where(rej, "Unknown", pk)
    out = dict(known_accuracy=float(np.mean(pk[kn] == fam[kn])),
               known_macro_f1_before_rejection=macro_f1(fam[kn], pk[kn], known),
               known_rejection_rate=float(rej[kn].mean()),
               unknown_recall=float(rej[unk].mean()) if unk.any() else None,
               unknown_auroc=auroc(unk, s) if unk.any() else None)
    b = fam == "Benign"
    out["benign_alert_rate"] = float(((pk[b] != "Benign") | rej[b]).mean()) if b.any() else None
    correct = kn & (pk == fam)
    out["known_correct_and_accepted_rate"] = float(np.sum(correct & ~rej) / kn.sum())
    out["closed_set_known_accuracy"] = out["known_accuracy"]
    out["known_accuracy_after_rejection"] = out["known_correct_and_accepted_rate"]
    out["n_known_accepted"] = int(np.sum(kn & ~rej))
    out["accepted_known_accuracy"] = float(np.sum(correct & ~rej) / np.sum(kn & ~rej)) if np.any(kn & ~rej) else None
    out["n_accepted"] = int(np.sum(~rej))
    out["accepted_sample_accuracy"] = float(np.sum(correct & ~rej) / np.sum(~rej)) if np.any(~rej) else None
    out["closed_set_balanced_accuracy"] = float(np.mean([np.mean(pk[kn & (fam == c)] == c) for c in known if np.any(kn & (fam == c))]))
    out["n_rejected"] = int(rej.sum())
    if unk.any():
        tp = np.sum(rej & unk); fp = np.sum(rej & kn); fn = np.sum(~rej & unk)
        out["unknown_precision"] = float(tp / (tp + fp)) if tp + fp else None
        out["unknown_f1"] = float(2 * tp / (2 * tp + fp + fn))
        out["unknown_prevalence"] = float(unk.mean())
        out["unknown_auprc"] = average_precision(unk, s)
        sk = np.sort(s[kn]); thr = sk[int(np.ceil(0.95 * len(sk))) - 1]
        out["fpr95"] = float(np.mean(s[unk] <= thr))
        truth = np.where(unk, "Unknown", fam)
        out["open_set_macro_f1"] = macro_f1(truth, final, list(known) + ["Unknown"])
        out["open_set_balanced_accuracy"] = float(np.mean([np.mean(final[truth == c] == c) for c in list(known) + ["Unknown"] if np.any(truth == c)]))
    out["benign_false_alarm_rate"] = out["benign_alert_rate"]
    out["benign_rejection_rate"] = float(rej[b].mean()) if b.any() else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out"); a = ap.parse_args()
    rows, ok = [], True
    for run in a.runs:
        run = Path(run)
        pred = pd.read_csv(run / "predictions.csv"); m = json.loads((run / "metrics.json").read_text())
        known = m["known_classes"]; open_set = not m.get("known_only", False) and pred["is_unknown"].any()
        r = recompute(pred, known)
        for k, v in r.items():
            ref = m.get(k)
            if k.startswith("unknown") and not open_set:
                v = None
            if k not in m:      # older (v1) metrics.json: metric not reported, nothing to compare
                rows.append(dict(run=str(run), metric=k, reported=None, recomputed=v, agree=None)); continue
            agree = (v is None and ref is None) or (v is not None and ref is not None and abs(v - ref) <= 1e-9)
            ok &= agree
            rows.append(dict(run=str(run), metric=k, reported=ref, recomputed=v, agree=agree))
    df = pd.DataFrame(rows)
    if a.out:
        df.to_csv(a.out, index=False)
    print(df.dropna(subset=["agree"]).groupby("run")["agree"].all().to_string())
    print("ALL METRICS INDEPENDENTLY REPRODUCED" if ok else "METRIC DISAGREEMENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
