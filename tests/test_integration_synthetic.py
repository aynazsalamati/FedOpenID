import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import PROJECT, SCHEMA
from fedopenid.data.ciciot2023 import DEV_ROLES, ManifestError, load_manifest_rows
from fedopenid.schema import LabelMapping
from fedopenid.simulation import SimConfig, run_simulation

PY = sys.executable
MAP = LabelMapping.load()


def load_dev(root, manifest):
    return load_manifest_rows(root, manifest, SCHEMA, MAP, roles=DEV_ROLES)


def test_raw_loader_verifies_hashes(synthetic_ciciot, tmp_path):
    root, manifest = synthetic_ciciot
    data = load_dev(root, manifest)
    assert data["_hash_verified"].all() and set(data["_split"]) == set(DEV_ROLES)
    # tamper one value in a copy -> must fail
    bad = tmp_path / "raw"; shutil.copytree(root, bad)
    f = bad / "DoS-UDP_Flood" / "DoS-UDP_Flood0.pcap.csv"
    df = pd.read_csv(f); df.loc[5, "IAT"] = df.loc[5, "IAT"] + 1e-9; df.to_csv(f, index=False)
    with pytest.raises(ManifestError):
        load_dev(bad, manifest)


def test_manifest_with_unknown_family_in_training_is_rejected(synthetic_ciciot, tmp_path):
    root, manifest = synthetic_ciciot
    m = pd.read_csv(manifest)
    m.loc[m["_family"].eq("BruteForce"), "_split"] = "train"
    p = tmp_path / "m.csv"; m.to_csv(p, index=False)
    with pytest.raises(ManifestError):
        load_dev(root, p)


def _cfg(**kw):
    base = dict(clients=4, rounds=2, steps=4, seed=42, evaluation="development", scenario="noniid_drift", class_balance=True)
    base.update(kw)
    return SimConfig(**base)


def test_partial_participation_selects_before_training(synthetic_ciciot):
    data = load_dev(*synthetic_ciciot)
    res = run_simulation(data, SCHEMA.features, _cfg(participation=.5), log=lambda m: None)
    r = res["rounds"]
    assert (r["trained"] == r["selected"]).all()            # only selected clients train
    assert r.groupby("round")["trained"].sum().eq(2).all()
    assert np.allclose(r.groupby("round")["weight"].sum(), 1.0)
    assert (r.loc[~r["arrived"], "weight"] == 0).all()
    c = res["communication"]
    assert (c["wasted_local_training_clients"] == 0).all()
    legacy = run_simulation(data, SCHEMA.features, _cfg(participation=.5, participation_mode="legacy_post_training"), log=lambda m: None)
    assert legacy["communication"]["wasted_local_training_clients"].eq(2).all()


def test_empty_arrival_skips_aggregation(synthetic_ciciot):
    data = load_dev(*synthetic_ciciot)
    res = run_simulation(data, SCHEMA.features, _cfg(participation=.25, dropout=.999999), log=lambda m: None)
    r = res["rounds"]
    assert r["skipped_round"].all() and (r["weight"] == 0).all()
    assert res["communication"]["post_round_broadcast_bytes"].eq(0).all()


def test_known_only_removes_every_unknown_row(synthetic_ciciot):
    data = load_dev(*synthetic_ciciot)
    res = run_simulation(data, SCHEMA.features, _cfg(known_only=True), log=lambda m: None)
    p = res["predictions"]
    assert not p["is_unknown"].any() and not p["rejected"].any()
    assert set(p["_family"]) <= set(res["known"])


def test_unknown_never_in_training_or_calibration(synthetic_ciciot):
    data = load_dev(*synthetic_ciciot)
    res = run_simulation(data, SCHEMA.features, _cfg(score_mode="prototype"), log=lambda m: None)
    assert set(res["roles"]["train_families"]) == set(res["known"])
    assert set(res["roles"]["calibration_families"]) <= set(res["known"])
    assert res["roles"]["unknown_families_in_evaluation"] == ["BruteForce"]


@pytest.mark.parametrize("reference", ["central", "local"])
def test_references_have_no_federated_communication(synthetic_ciciot, reference):
    data = load_dev(*synthetic_ciciot)
    res = run_simulation(data, SCHEMA.features, _cfg(reference=reference, known_only=True), log=lambda m: None)
    c = res["communication"]
    assert (c["execution"] == reference).all() and c["upload_received_bytes"].eq(0).all()
    assert (res["rounds"]["execution"] == reference).all()


def run_cli(args, cwd=PROJECT):
    r = subprocess.run([PY, str(PROJECT / "scripts/train_federated.py")] + args, cwd=cwd, capture_output=True, text=True)
    return r


def test_cli_end_to_end_reload_and_determinism(synthetic_ciciot, tmp_path):
    root, manifest = synthetic_ciciot
    common = ["--data", str(root), "--manifest", str(manifest), "--development", "--rounds", "2", "--steps", "4",
              "--scenario", "noniid_drift", "--score-mode", "prototype", "--class-balance", "--seed", "42"]
    a = run_cli(common + ["--out", str(tmp_path / "a")]); b = run_cli(common + ["--out", str(tmp_path / "b")])
    assert a.returncode == 0, a.stderr[-3000:]
    assert b.returncode == 0, b.stderr[-3000:]
    checks = json.loads((tmp_path / "a/protocol_checks.json").read_text())
    assert all(v is not False for v in checks.values()), checks
    za, zb = np.load(tmp_path / "a/model.npz"), np.load(tmp_path / "b/model.npz")
    assert za.files == zb.files and all(np.array_equal(za[k], zb[k]) for k in za.files)
    rec = json.loads((tmp_path / "a/run_record.json").read_text())
    assert rec["exit_code"] == 0 and rec["code_tree_sha256"] and rec["data_provenance"]["manifest_sha256"]


def test_cli_failure_records_exit_code(synthetic_ciciot, tmp_path):
    root, manifest = synthetic_ciciot
    r = run_cli(["--data", str(root), "--manifest", str(manifest), "--development", "--clients", "50", "--out", str(tmp_path / "f")])
    assert r.returncode != 0
    assert json.loads((tmp_path / "f/run_record.json").read_text())["exit_code"] != 0


def test_baselines_and_external_inference(synthetic_ciciot, synthetic_iomt, tmp_path):
    root, manifest = synthetic_ciciot
    fed = tmp_path / "fed"
    r = run_cli(["--data", str(root), "--manifest", str(manifest), "--development", "--rounds", "2", "--steps", "4", "--out", str(fed)])
    assert r.returncode == 0, r.stderr[-3000:]
    for model in ("sklearn_mlp", "hgb_tree"):
        b = subprocess.run([PY, str(PROJECT / "scripts/run_baseline.py"), "--model", model, "--data", str(root), "--manifest", str(manifest),
                            "--assignment-from", str(fed), "--development", "--epochs", "3", "--max-iter", "10", "--out", str(tmp_path / model)],
                           capture_output=True, text=True)
        assert b.returncode == 0, b.stderr[-3000:]
    before = (fed / "model.npz").read_bytes()
    ext = [PY, str(PROJECT / "scripts/external_inference.py"), "--bundle", str(fed), "--iomt-root", str(synthetic_iomt)]
    e = subprocess.run(ext + ["--split", "train", "--allow-provisional-schema", "--out", str(tmp_path / "ext")], capture_output=True, text=True)
    assert e.returncode == 0, e.stderr[-3000:]
    m = json.loads((tmp_path / "ext/external_metrics.json").read_text())
    assert m["recalibrated"] is False and m["fitted_on_external"] is False
    assert set(m["novel_family_recognition"]["families"]) == {"Spoofing", "MQTT"}
    assert (fed / "model.npz").read_bytes() == before
    t = subprocess.run(ext + ["--split", "test", "--allow-provisional-schema", "--out", str(tmp_path / "ext2")], capture_output=True, text=True)
    assert t.returncode != 0 and "reserved independent test" in t.stderr
    s = subprocess.run(ext + ["--split", "train", "--out", str(tmp_path / "ext3")], capture_output=True, text=True)
    assert s.returncode != 0  # internal schema bundle is refused without the frozen transfer schema
