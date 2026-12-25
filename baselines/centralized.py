"""Historical centralized MLP(64,32) baseline and pooled histogram-gradient-boosted tree reference.

* ``sklearn_mlp``: repaired train_baseline.py model -- MLPClassifier(64,32), training-only median
  imputation + standardisation, epoch selected by validation macro-F1, maximum-softmax rejection with
  an order-statistic threshold on known calibration rows.  This is the HISTORICAL baseline; it is not
  architecture- or budget-matched to the federated MLP and must not be presented as such.
* ``hgb_tree``: HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.1, early_stopping=False),
  training-only median imputation (manuscript Table "model architectures"). ``max_iter`` is not stated in
  the manuscript; the scikit-learn default (100) is used and recorded as an unrecovered assumption.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from fedopenid.scoring import calibrate_threshold


def _xy(data, features, known, role):
    part = data[data["_split"].eq(role)]
    y = part["_family"].map({c: i for i, c in enumerate(known)}).fillna(-1).to_numpy(dtype=int)
    return part, part[list(features)], y


def train_sklearn_mlp(data, features, known, seed, epochs=30, batch_size=256, log=print):
    tr, xtr, ytr = _xy(data, features, known, "train")
    va, xva, yva = _xy(data, features, known, "val")
    if (ytr < 0).any() or (yva < 0).any():
        raise ValueError("Unknown families in train/val")
    empty = xtr.isna().all()
    if empty.any():
        raise ValueError(f"All-missing train features {list(empty[empty].index)}")
    imp = SimpleImputer(strategy="median"); sc = StandardScaler()
    xt = sc.fit_transform(imp.fit_transform(xtr)).astype("float32")
    xv = sc.transform(imp.transform(xva)).astype("float32")
    model = MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=min(batch_size, len(ytr)), random_state=seed,
                          learning_rate_init=.001, shuffle=True)
    best, best_f1, history = None, -1, []
    for epoch in range(1, epochs + 1):
        model.partial_fit(xt, ytr, classes=np.arange(len(known)))
        score = f1_score(yva, model.predict(xv), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": model.loss_, "val_macro_f1": score})
        if score > best_f1:
            best_f1, best = score, copy.deepcopy(model)
    return dict(kind="sklearn_mlp_64_32", model=best, imputer=imp, scaler=sc, history=pd.DataFrame(history), best_val_macro_f1=best_f1)


def train_hgb_tree(data, features, known, seed, max_iter=100, log=print):
    tr, xtr, ytr = _xy(data, features, known, "train")
    if (ytr < 0).any():
        raise ValueError("Unknown families in train")
    imp = SimpleImputer(strategy="median")
    model = HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.1, early_stopping=False, max_iter=max_iter, random_state=seed)
    model.fit(imp.fit_transform(xtr), ytr)
    return dict(kind="hgb_tree_31_leaves", model=model, imputer=imp, scaler=None, max_iter=max_iter)


def predict_proba(bundle, frame, features):
    x = bundle["imputer"].transform(frame[list(features)])
    if bundle["scaler"] is not None:
        x = bundle["scaler"].transform(x).astype("float32")
    return bundle["model"].predict_proba(x)


def evaluate(bundle, data, features, known, client, rho, eval_roles, known_only, threshold_scope="client"):
    """Maximum-softmax rejection with thresholds computed on known calibration rows only."""
    cal_mask = data["_split"].eq("cal").to_numpy()
    if not set(data.loc[cal_mask, "_family"]).issubset(known):
        raise ValueError("Calibration contains unknown families")
    cal_scores = 1 - predict_proba(bundle, data[cal_mask], features).max(axis=1)
    K = int(client.max()) + 1
    if threshold_scope == "client":
        thresholds = [calibrate_threshold(cal_scores[client[cal_mask] == k], rho) for k in range(K)]
    else:
        thresholds = [calibrate_threshold(cal_scores, rho)] * K
    ev = data["_split"].isin(eval_roles).to_numpy()
    part = data[ev]
    prob = predict_proba(bundle, part, features)
    s = 1 - prob.max(axis=1)
    thr = np.array(thresholds)[client[ev]]
    rej = np.zeros(len(s), dtype=bool) if known_only else s > thr
    y = part["_family"].map({c: i for i, c in enumerate(known)}).fillna(-1).to_numpy(dtype=int)
    out = part[["_source", "_row", "_fine", "_family", "_split"]].copy()
    out["_client"] = client[ev]; out["true_index"] = y; out["is_unknown"] = y < 0; out["score"] = s; out["threshold"] = thr
    out["rejected"] = rej; out["predicted_known"] = [known[i] for i in prob.argmax(1)]
    out["final_prediction"] = np.where(rej, "Unknown", out["predicted_known"])
    for j, c in enumerate(known):
        out[f"prob_{c}"] = prob[:, j]
    return out, thresholds
