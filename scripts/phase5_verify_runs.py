"""Phase V integrity and provenance verification of every confirmation run (independent of the runner's bookkeeping).
Per run: expected directory exists; execution.log command equals the plan command for its loader phase (v1.2 raw for the 72 runs completed
before the v1.3 pause, v1.3 cache otherwise); run_record seed / manifest sha256 / data source hashes match the frozen files; protocol checks
all true; artifacts present; predictions contain exactly the 2,368 reserved test rows and no other role. Writes run_integrity.csv and
CONFIRMATION_RUN_SHA256SUMS.txt (sha256 of model, checkpoints, predictions, metrics, log for every run)."""
import hashlib, json, subprocess, sys
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT / "scripts")); sys.argv = sys.argv[:1]
import phase4_confirmation as pc  # noqa: E402  (job enumeration only)

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
P = pc.load_plan("confirm"); M = P["modes"]["confirm"]; O = PROJECT / M["output_dir"]
paused = set(json.loads((O / "pause_placeholders.json").read_text()))
man_sha = sha(PROJECT / M["manifest"]); src_sha = sha(PROJECT / "data_manifests/ciciot2023_source_sha256.json")
cache_files = json.loads((PROJECT / "data_manifests/exec_cache_confirm/cache_metadata.json").read_text())["files"]
ART = ["model.npz", "round_checkpoints.npz", "initial_model.npz", "predictions.csv", "metrics.json", "execution.log", "run_record.json", "client_assignment.csv"]


def flat_true(o):
    return all(flat_true(v) for v in o.values()) if isinstance(o, dict) else (bool(o) if isinstance(o, bool) else True)


rows, sums = [], []
for d, cmd in pc.jobs(P, "confirm"):
    phase = "v1.3_cache" if str(d) in paused else "v1.2_raw"
    if phase == "v1.2_raw":
        cmd = [cmd[0], cmd[1], *M["data_args_v1.2_raw_used_for_first_72_runs"], *cmd[2 + len(M["data_args"]):]]
    r = dict(run=str(d.relative_to(PROJECT)), phase=phase, exists=d.exists())
    if d.exists():
        r["artifacts_present"] = all((d / a).exists() for a in ART)
        log = (d / "execution.log").read_text(encoding="utf8").splitlines()[0] if (d / "execution.log").exists() else ""
        r["command_matches_plan"] = log == subprocess.list2cmdline(cmd)
        rr = json.loads((d / "run_record.json").read_text()); pv = rr.get("data_provenance", {})
        r["seed_ok"] = rr.get("seed") == int(d.name.rsplit("__seed", 1)[1])
        r["manifest_sha_ok"] = pv.get("manifest_sha256") == man_sha
        r["data_source_ok"] = (pv.get("source_sha256_file") == src_sha) if phase == "v1.2_raw" else (pv.get("cache_files_sha256") == cache_files)
        r["protocol_checks_ok"] = flat_true(rr.get("protocol_checks", {}))
        pr = pd.read_csv(d / "predictions.csv", usecols=["_source", "_row", "_split"])
        r["predictions_reserved_only"] = bool(pr._split.eq("test").all() and len(pr) == 2368 and not pr.duplicated().any())
        try:
            json.loads((d / "metrics.json").read_text()); r["metrics_valid"] = True
        except Exception:
            r["metrics_valid"] = False
        sums += [f"{sha(d / a)}  {(d / a).relative_to(PROJECT).as_posix()}" for a in ART if (d / a).exists()]
    rows.append(r)
df = pd.DataFrame(rows); chk = [c for c in df.columns if c not in ("run", "phase")]
df["all_ok"] = df[chk].fillna(False).astype(bool).all(axis=1); df.to_csv(O / "run_integrity.csv", index=False)
(O / "CONFIRMATION_RUN_SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
print(json.dumps(dict(runs=len(df), all_ok=int(df.all_ok.sum()), by_phase=df.groupby("phase").all_ok.agg(["sum", "count"]).to_dict(),
                      failing_checks={c: int((~df[c].fillna(False).astype(bool)).sum()) for c in chk}), indent=1))
