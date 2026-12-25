"""Metrics computed exclusively from a predictions table (so they can be recomputed from files)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


METRIC_VERSION = "2"  # v1 keys unchanged; v2 adds the explicitly defined open-set metrics (docs/METRICS.md)


def fpr_at_95_known_acceptance(score_known, score_unknown):
    """Fraction of unknown rows accepted as known at the threshold accepting >= 95% of known rows.

    t = s_known_(j), j = ceil(0.95 n_known) (same order-statistic rule as calibration); accepted iff s <= t.
    """
    s = np.sort(np.asarray(score_known, dtype=float))
    t = s[int(np.ceil(0.95 * len(s))) - 1]
    return float(np.mean(np.asarray(score_unknown, dtype=float) <= t))


def compute_metrics(pred: pd.DataFrame, known: list, open_set: bool = True) -> dict:
    unk = pred["is_unknown"].to_numpy(dtype=bool)
    kn = ~unk
    true = pred["true_index"].to_numpy()
    p_idx = pred["predicted_known"].map({c: i for i, c in enumerate(known)}).to_numpy()
    rej = pred["rejected"].to_numpy(dtype=bool)
    s = pred["score"].to_numpy(dtype=float)
    fam = pred["_family"].to_numpy()
    m = {
        "n_evaluated": int(len(pred)), "n_known": int(kn.sum()), "n_unknown": int(unk.sum()),
        "known_accuracy": float((p_idx[kn] == true[kn]).mean()) if kn.any() else None,
        "known_macro_f1_before_rejection": float(f1_score(true[kn], p_idx[kn], labels=np.arange(len(known)), average="macro", zero_division=0)) if kn.any() else None,
        "known_rejection_rate": float(rej[kn].mean()) if kn.any() else None,
        "known_correct_and_accepted_rate": float(((p_idx[kn] == true[kn]) & ~rej[kn]).mean()) if kn.any() else None,
        "unknown_recall": float(rej[unk].mean()) if (open_set and unk.any()) else None,
        "unknown_auroc": float(roc_auc_score(unk, s)) if (open_set and unk.any() and kn.any()) else None,
    }
    benign = fam == "Benign"
    m["benign_alert_rate"] = float(((p_idx[benign] != 0) | rej[benign]).mean()) if benign.any() else None
    m["unknown_accepted_as_benign_rate"] = float(((p_idx[unk] == 0) & ~rej[unk]).mean()) if (open_set and unk.any()) else None
    # ---- v2: explicitly defined metrics (denominators in docs/METRICS.md) ----
    corr = np.zeros(len(pred), dtype=bool); corr[kn] = p_idx[kn] == true[kn]
    acc_kn = kn & ~rej
    m["closed_set_known_accuracy"] = m["known_accuracy"]
    m["known_accuracy_after_rejection"] = m["known_correct_and_accepted_rate"]
    m["n_known_accepted"] = int(acc_kn.sum())
    m["accepted_known_accuracy"] = float(corr[acc_kn].mean()) if acc_kn.any() else None
    m["n_accepted"] = int((~rej).sum())
    m["accepted_sample_accuracy"] = float(corr[~rej].mean()) if (~rej).any() else None  # accepted unknown rows count as errors
    m["closed_set_balanced_accuracy"] = (float(np.mean([(p_idx[kn & (true == c)] == c).mean() for c in range(len(known)) if (kn & (true == c)).any()]))
                                         if kn.any() else None)
    m["n_rejected"] = int(rej.sum())
    if open_set and unk.any():
        tp = int((rej & unk).sum()); fp = int((rej & kn).sum()); fn = int((~rej & unk).sum())
        m["unknown_precision"] = tp / (tp + fp) if tp + fp else None
        m["unknown_f1"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        m["unknown_prevalence"] = float(unk.mean())
        m["unknown_auprc"] = float(average_precision_score(unk, s)) if kn.any() else None
        m["fpr95"] = fpr_at_95_known_acceptance(s[kn], s[unk]) if kn.any() else None
        labels = list(known) + ["Unknown"]
        truth = np.where(unk, "Unknown", fam).astype(object); final = pred["final_prediction"].astype(str).to_numpy()
        m["open_set_macro_f1"] = float(f1_score(truth, final, labels=labels, average="macro", zero_division=0))
        rec = [float((final[truth == c] == c).mean()) for c in labels if (truth == c).any()]
        m["open_set_balanced_accuracy"] = float(np.mean(rec))
    else:
        for k in ("unknown_precision", "unknown_f1", "unknown_prevalence", "unknown_auprc", "fpr95", "open_set_macro_f1", "open_set_balanced_accuracy"):
            m[k] = None
    m["benign_false_alarm_rate"] = m["benign_alert_rate"]
    m["benign_rejection_rate"] = float(rej[benign].mean()) if benign.any() else None
    m["metric_version"] = METRIC_VERSION
    return m


def per_family(pred, known):
    rows = []
    kmap = {c: i for i, c in enumerate(known)}
    for family, g in pred.groupby("_family"):
        is_known = family in kmap
        corr = g["predicted_known"].eq(family).to_numpy()
        rej = g["rejected"].to_numpy(dtype=bool)
        rows.append(dict(family=family, count=len(g), known=is_known, rejection_rate=float(rej.mean()),
                         known_accuracy_before_rejection=float(corr.mean()) if is_known else None,
                         correct_and_accepted_rate=float((corr & ~rej).mean()) if is_known else None))
    return pd.DataFrame(rows)


def per_client(pred):
    rows = []
    for k, g in pred.groupby("_client"):
        kn = ~g["is_unknown"].to_numpy(dtype=bool); rej = g["rejected"].to_numpy(dtype=bool)
        corr = (g["predicted_known"] == g["_family"]).to_numpy()
        rows.append(dict(client=int(k), known_count=int(kn.sum()), unknown_count=int((~kn).sum()),
                         known_accuracy=float(corr[kn].mean()) if kn.any() else None,
                         known_rejection_rate=float(rej[kn].mean()) if kn.any() else None,
                         unknown_recall=float(rej[~kn].mean()) if (~kn).any() else None))
    return pd.DataFrame(rows)


def confusion(pred, known):
    labels = list(known) + ["Unknown"]
    truth = np.where(pred["is_unknown"], "Unknown", pred["_family"])
    return pd.crosstab(pd.Categorical(truth, categories=labels), pd.Categorical(pred["final_prediction"], categories=labels), dropna=False)
