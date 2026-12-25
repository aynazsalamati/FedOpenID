"""Phase IV: confirmation-protocol safeguards (seen split, lock, statistics, missing handling)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase4_confirmation as pc  # noqa: E402

SEEN = ROOT / "data_manifests/ciciot2023_grouped_dev_seen"


def test_seen_rows_never_reach_the_engine():
    held = pd.read_csv(SEEN / "seen_holdout.csv.gz", usecols=["_source", "_row", "_split", "_seen_role"])
    man = pd.read_csv(SEEN / "manifest.csv", usecols=["_source", "_row"]); dev = pd.read_csv(SEEN / "development.csv.gz", usecols=["_source", "_row"])
    k = set(zip(held._source, held._row))
    assert not k & set(zip(man._source, man._row)) and not k & set(zip(dev._source, dev._row))
    assert set(held._split) == {"train"} and set(held._seen_role) == {"seen_cal", "seen_test"}
    meta = json.loads((SEEN / "split_metadata.json").read_text()); r = meta["rows"]
    assert abs(r["seen_test"] / (r["fit"] + r["seen_cal"] + r["seen_test"]) - .15) < .01


def _frozen_engine_patch(monkeypatch):
    """Phase VI changed one line of scripts/train_federated.py (round-trip CSV parse in an integrity check). Verify via git that the
    confirmation-frozen version (commit 78d26ab) matches the plan hash and differs from the current file only in that line, then let
    load_plan see the frozen hash for this file."""
    import hashlib, json, subprocess
    plan = json.loads((ROOT / "FINAL_CONFIRMATION_PLAN.json").read_text()); f = "scripts/train_federated.py"
    old = subprocess.run(["git", "show", f"78d26ab:{f}"], cwd=ROOT, capture_output=True).stdout
    assert hashlib.sha256(old).hexdigest() == plan["freeze"]["code_sha256"][f]
    new = (ROOT / f).read_bytes(); ol, nl = old.decode().splitlines(), new.decode().splitlines()
    diff = [(a, b) for a, b in zip(ol, nl) if a != b]
    assert len(ol) == len(nl) and len(diff) == 1 and "float_precision='round_trip'" in diff[0][1]
    real = pc.sha
    monkeypatch.setattr(pc, "sha", lambda p: plan["freeze"]["code_sha256"][f] if str(p).replace("\\", "/").endswith(f) else real(p))


def test_confirmation_is_locked_without_approval(monkeypatch):
    _frozen_engine_patch(monkeypatch)
    appr = ROOT / "configs/CONFIRMATION_APPROVAL.json"
    if appr.exists():  # Phase V: approval exists and must pin the frozen plan hash
        import json
        assert json.loads(appr.read_text())["plan_sha256"] == (ROOT / "configs/FINAL_CONFIRMATION_PLAN.sha256").read_text().split()[0]
        pc.load_plan("confirm")
        real = type(appr).exists
        monkeypatch.setattr(type(appr), "exists", lambda self: False if self.name == "CONFIRMATION_APPROVAL.json" else real(self))
    with pytest.raises(SystemExit, match="LOCKED"):
        pc.load_plan("confirm")


def test_holm_and_signflip():
    assert np.allclose(pc.holm([.01, .04, .03]), [.03, .06, .06])
    assert pc.signflip_p(np.ones(5), "greater") == pytest.approx(1 / 32)


def test_worst_case_missing_handling():
    P = {"modes": {"rehearsal": {"seeds": [1, 2, 3]}}, "statistical_analysis_plan": {"alpha_familywise": .05, "primary_hypotheses": {
        "H": {"statement": "", "type": "paired_difference", "metric": "m", "arm": "A", "comparator": "B", "scenarios": ["s"], "null_value": 0., "alternative": "greater"}}}}
    df = pd.DataFrame(dict(scenario="s", arm=["A", "A", "B", "B", "B"], seed=[1, 2, 1, 2, 3], m=[.5, .5, .4, .4, .9]))
    r = pc.analyse(P, "rehearsal", df)  # A missing seed 3 -> 0; B present: diff = (.1, .1, -.9)
    assert r.estimate.iloc[0] == pytest.approx((.1 + .1 - .9) / 3)


def test_tau_attribution_target():
    conf = np.array([.9, .8, .7, .6]); ok = np.array([1, 1, 0, 0], bool)
    assert pc.tau_attribution(conf, ok, .8) == .8 and pc.tau_attribution(conf, ~np.ones(4, bool), .8) == np.inf
