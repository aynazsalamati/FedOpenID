"""Phase II 2B/2C: score direction, ROC inputs and every metric on fixtures with hand-computed values."""
import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from conftest import PROJECT
from fedopenid.evaluation import compute_metrics, fpr_at_95_known_acceptance
from fedopenid.model import init_params
from fedopenid.scoring import calibrate_threshold, prototype_distance, softmax_score

spec = importlib.util.spec_from_file_location("recompute", PROJECT / "scripts/recompute_metrics.py")
rec = importlib.util.module_from_spec(spec); spec.loader.exec_module(rec)


@pytest.mark.parametrize("unk_scores,known_scores,expected", [
    ([.9, .8], [.1, .2], 1.0),          # unknowns more uncertain: perfect
    ([.1, .2], [.9, .8], 0.0),          # reversed ranking: AUROC 0 (not 1)
    ([.5, .5], [.5, .5], 0.5),          # ties
    ([.9, .4], [.5, .1], 0.75),         # 3 of 4 pairs ordered correctly
])
def test_auroc_positive_class_is_unknown(unk_scores, known_scores, expected):
    s = np.array(unk_scores + known_scores); pos = np.array([True] * len(unk_scores) + [False] * len(known_scores))
    assert roc_auc_score(pos, s) == pytest.approx(expected)
    assert rec.auroc(pos, s) == pytest.approx(expected)


def test_softmax_score_is_uncertainty():
    p = init_params(np.random.default_rng(0), 2, (4,), 3, "legacy")
    p = [np.zeros_like(v) for v in p]
    uniform = softmax_score(p, np.zeros((1, 2)))[0]
    assert uniform == pytest.approx(1 - 1 / 3)                 # maximal uncertainty for 3 classes
    p[-1] = np.array([10., 0., 0.])                            # confident logit bias
    assert softmax_score(p, np.zeros((1, 2)))[0] < .001       # confident -> low unknown score


def test_prototype_distance_direction():
    means = np.array([[0., 0.], [5., 5.]]); var = np.array([1., 4.])
    d = prototype_distance(np.array([[0., 0.], [1., 0.], [0., 2.], [10., 10.]]), means, var)
    assert d[0] == 0 and d[1] == pytest.approx(1.0) and d[2] == pytest.approx(1.0) and d[3] == pytest.approx(25 + 25 / 4)


def test_threshold_direction_rejects_high_scores():
    cal = np.arange(1, 101, dtype=float)
    tau = calibrate_threshold(cal, .05)
    assert tau == 95 and np.mean(cal > tau) == pytest.approx(.05)


def test_average_precision_and_fpr95_fixtures():
    y = np.array([1, 0, 1, 0], bool); s = np.array([.9, .8, .7, .1])
    assert average_precision_score(y, s) == pytest.approx(5 / 6) and rec.average_precision(y, s) == pytest.approx(5 / 6)
    assert fpr_at_95_known_acceptance(np.arange(1, 21.), [18.5, 19, 19.5, 25]) == .5


def _table():
    # rows: Benign ok | Benign->DDoS | DDoS rejected | DDoS ok | unknown rejected | unknown accepted as DDoS
    t = pd.DataFrame(dict(_family=["Benign", "Benign", "DDoS", "DDoS", "Web", "Web"],
                          true_index=[0, 0, 1, 1, -1, -1], is_unknown=[False] * 4 + [True] * 2,
                          predicted_known=["Benign", "DDoS", "DDoS", "DDoS", "Benign", "DDoS"],
                          rejected=[False, False, True, False, True, False],
                          score=[.1, .3, .8, .2, .9, .25], _client=0))
    t["final_prediction"] = np.where(t.rejected, "Unknown", t.predicted_known)
    return t


EXPECTED = dict(known_accuracy=.75, closed_set_known_accuracy=.75, closed_set_balanced_accuracy=.75,
                known_rejection_rate=.25, known_accuracy_after_rejection=.5, accepted_known_accuracy=2 / 3,
                accepted_sample_accuracy=.5, unknown_recall=.5, unknown_precision=.5, unknown_f1=.5,
                unknown_auroc=.75, unknown_auprc=.75, fpr95=.5, benign_alert_rate=.5, benign_false_alarm_rate=.5,
                benign_rejection_rate=0.0, open_set_macro_f1=(2 / 3 + .4 + .5) / 3, open_set_balanced_accuracy=.5,
                unknown_prevalence=1 / 3, unknown_accepted_as_benign_rate=0.0, known_macro_f1_before_rejection=(2 / 3 + .8) / 2)


def test_metrics_match_hand_computation():
    m = compute_metrics(_table(), ["Benign", "DDoS"])
    for k, v in EXPECTED.items():
        assert m[k] == pytest.approx(v), k


def test_independent_recomputation_matches():
    m = compute_metrics(_table(), ["Benign", "DDoS"]); r = rec.recompute(_table(), ["Benign", "DDoS"])
    for k, v in r.items():
        if v is not None and k in m:
            assert m[k] == pytest.approx(v, abs=1e-12), k
