"""Phase III-D: hierarchical novelty pipeline decision logic."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase3d_pipeline import decide, tau_attribution  # noqa: E402


def test_tau_attribution_meets_target_and_maximises_coverage():
    conf = np.array([.9, .8, .7, .6, .5]); ok = np.array([1, 1, 1, 0, 0], bool)
    t = tau_attribution(conf, ok, .8)
    assert t == .7 and ok[conf >= t].mean() >= .8
    assert tau_attribution(conf, np.zeros(5, bool)) == np.inf and tau_attribution(np.array([]), np.array([], bool)) == np.inf


def test_decide_never_outputs_unknown_family():
    s = np.array([.1, 2., 2.]); conf = np.array([.99, .9, .2])
    nov, att, lab = decide(s, conf, np.zeros(3, int), 1., .5)
    assert list(lab) == ["familiar", "novel_likely", "novel_uncertain"] and "unknown" not in " ".join(lab)
