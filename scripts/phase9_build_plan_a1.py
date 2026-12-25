"""Phase IX amendment A1: derive the amended PHASE9_PLAN.json from the F1 plan (kept as PHASE9_PLAN_F1.json) and the
outputs of scripts/phase9_prepare.py. Adds the execution block and the freeze hashes used by scripts/phase9_run.py.
Usage: .venv/Scripts/python -I scripts/phase9_build_plan_a1.py <repo_root>
"""
import hashlib, json, os, shutil, sys

R = sys.argv[1]; J = lambda *p: os.path.join(R, *p)
sha = lambda p: hashlib.sha256(open(J(p), "rb").read()).hexdigest()
if not os.path.exists(J("PHASE9_PLAN_F1.json")):
    shutil.copyfile(J("PHASE9_PLAN.json"), J("PHASE9_PLAN_F1.json")); shutil.copyfile(J("PHASE9_PLAN.json.sha256"), J("PHASE9_PLAN_F1.json.sha256"))
P = json.load(open(J("PHASE9_PLAN_F1.json")))
rep = json.load(open(J("runs/phase9/audit/prepare_report.json")))
schema = json.load(open(J("configs/feature_schema_phase9_prism.json")))
ext = json.load(open(J("EXTERNAL_EVALUATION_PLAN.json")))
GRID = P["scenarios"]["attack_grid"]; SC = GRID + [P["scenarios"]["safety"]]
ARMS = {"A0_SC": ["--ablation", "sample-count", "--clip-mode", "median", "--shift-mode", "off"],
        "A1_Q": ["--ablation", "no-consistency", "--clip-mode", "median", "--shift-mode", "off"],
        "A2_C_avg": ["--ablation", "no-quality", "--clip-mode", "median", "--shift-mode", "off"],
        "A3_C_GM": ["--ablation", "no-quality", "--clip-mode", "median", "--reference-mode", "geomedian_ema", "--shift-mode", "off"],
        "A4_QC_avg": ["--ablation", "full", "--clip-mode", "median", "--shift-mode", "off"],
        "A5_V2": ["--ablation", "full", "--clip-mode", "median", "--reference-mode", "geomedian_ema", "--shift-mode", "off"],
        "B1_GM_orig": ["--ablation", "sample-count", "--shift-mode", "off", "--aggregator", "geomedian"]}
assert all(" ".join(v) == P["arms"][k] for k, v in ARMS.items())
ts = rep["test_samples"]

P.update(status="AMENDED_A1_FROZEN_BEFORE_REHEARSAL", amended_on="2026-12-20", supersedes={"file": "PHASE9_PLAN_F1.json", "sha256": sha("PHASE9_PLAN_F1.json")})
P["amendment_A1"] = {
 "A1.1_primary_sample": "behaviour-label sampling: class = label_behaviour family over all captures in which it occurs, gap excluded; background BENIGN records inside every capture (attack captures included) and DOS-* edge records inside DDoS captures are eligible. Per class 20,000 water-filled equally over the captures holding that class; rng([9000, capture index, class index]).",
 "A1.2_sensitivity_sample": "the F1 capture-label-concordant sample, unchanged (content SHA-256 reproduced exactly), analysed with the same endpoints and tests as a sensitivity analysis",
 "A1.3_features": "the two lookahead_1s features are removed from the primary schema",
 "A1.4_dos_ddos": "semantics audit: runs/phase9/audit/dos_ddos_semantics.csv (ground-truth n_attackers_10s; not a model input)",
 "A1.5_leakage": "role-boundary audit: runs/phase9/audit/role_boundary_leakage.json; the first 11 s of every CICIoT2023 recording are excluded from all roles and from the rehearsal sets",
 "A1.6_freeze": "plan, sample manifests, cache, schema, runner and analysis scripts are hashed below and committed before the rehearsal"}
P["features"].update(count=schema["n_features"], list_file="configs/feature_schema_phase9_prism.json",
                     list_sha256_newline_joined=hashlib.sha256("\n".join(schema["features"]).encode()).hexdigest(),
                     lookahead_1s_kept=[], lookahead_note="removed by amendment A1.3",
                     dropped_constant_on_train=schema["dropped_constant_on_train"])
P["record_eligibility"]["family_match"] = ("training roles: a record is used only if its label family equals its group's family (unchanged); "
                                           "primary test sample: behaviour labels, all captures (A1.1); sensitivity test sample: family match (F1 rule)")
P["record_eligibility"]["role_boundary_buffer_s"] = rep["leakage"]["buffer_s"]
P["training"].update(cache_dir="data_manifests/phase9_prism_cache", cache_rows=rep["cache"]["rows_by_role"],
                     adaptation="within a group: the frozen choice of at most 3 recordings, rows water-filled over them (over all recordings of the group if still short)")
P["test_sample"] = {
 "seed": 9000, "per_class_target": 20000,
 "primary_behaviour": {**ts["primary_behaviour"], "file": "data_manifests/phase9/iiot2025_test_sample_primary_behaviour.csv.gz"},
 "sensitivity_concordant": {**ts["sens_concordant"], "file": "data_manifests/phase9/iiot2025_test_sample_sens_concordant.csv.gz"},
 "rule": P["test_sample"]["rule"], "prevalence_note": P["test_sample"]["prevalence_note"], "same_sample_for_every_arm_and_seed": True}
P["endpoints"]["capture_level"] = ("acc_j = share of attack capture j's sampled records of j's own family predicted as that family, "
                                   "averaged over seeds and grid scenarios within an arm; d_j = acc_j(A) - acc_j(B); 73 attack captures")
P["dos_ddos_semantics"] = rep["dos_ddos_semantics"]
P["role_boundary_leakage"] = rep["leakage"]
P["execution"] = {
 "fixed_config": ext["fixed_config"], "arms": ARMS, "scenarios": {k: ext["scenarios"][k] for k in SC},
 "schema": "configs/feature_schema_phase9_prism.json",
 "data_args": ["--prepared-cache", "data_manifests/phase9_prism_cache", "--manifest", "data_manifests/phase9_prism_cache/manifest.csv",
               "--development", "--schema", "configs/feature_schema_phase9_prism.json"],
 "modes": {
  "rehearsal": {"purpose": "DEVELOPMENT ONLY (F3): CICIoT2023 validation-role stand-in sets; not evidence", "seeds": [42, 43],
                "output_dir": "runs/phase9/rehearsal",
                "eval_frames": {"primary_behaviour": "runs/phase9/rehearsal_eval_primary_behaviour.pkl",
                                "sens_concordant": "runs/phase9/rehearsal_eval_sens_concordant.pkl"}},
  "main": {"purpose": "F4, locked until configs/PHASE9_F4_APPROVAL.json names this plan's SHA-256", "seeds": list(range(3000, 3080)),
           "output_dir": "runs/phase9/main",
           "eval_manifests": {"primary_behaviour": "data_manifests/phase9/iiot2025_test_sample_primary_behaviour.csv.gz",
                              "sens_concordant": "data_manifests/phase9/iiot2025_test_sample_sens_concordant.csv.gz"},
           "eval_frames": {"primary_behaviour": "built at F4", "sens_concordant": "built at F4"}}},
 "analysis": "scripts/phase9_analyse.py <endpoints_primary_behaviour.csv> <out> --clusters runs/phase9_f1/iiot2025_capture_clusters.csv; the sensitivity sample is analysed with the same call",
 "note": "Arms run under the engine's --development flag: test-role rows are never loaded by train_federated; the engine's own metrics are not endpoints."}
code = ["scripts/phase9_run.py", "scripts/phase9_analyse.py", "scripts/phase9_prepare.py", "scripts/phase9_build_plan_a1.py",
        "scripts/train_federated.py", "fedopenid/simulation.py", "fedopenid/aggregation.py", "fedopenid/model.py", "fedopenid/preprocessing.py",
        "fedopenid/artifacts.py", "fedopenid/scoring.py", "fedopenid/allocation.py", "fedopenid/data/ciciot2023.py"]
data = ["configs/feature_schema_phase9_prism.json", "data_manifests/phase9_prism_cache/manifest.csv",
        "data_manifests/phase9_prism_cache/known_roles.pkl", "data_manifests/phase9_prism_cache/cache_metadata.json",
        "data_manifests/phase9/iiot2025_test_sample_primary_behaviour.csv.gz", "data_manifests/phase9/iiot2025_test_sample_sens_concordant.csv.gz",
        "runs/phase9/rehearsal_eval_primary_behaviour.pkl", "runs/phase9/rehearsal_eval_sens_concordant.pkl", "runs/phase9_f1/iiot2025_capture_clusters.csv"]
P["freeze"] = {"code_sha256": {f: sha(f) for f in code}, "data_sha256": {f: sha(f) for f in data}}
s = json.dumps(P, indent=1, default=int)
open(J("PHASE9_PLAN.json"), "w", newline="\n").write(s)
h = hashlib.sha256(s.encode()).hexdigest()
open(J("PHASE9_PLAN.json.sha256"), "w", newline="\n").write(f"{h}  PHASE9_PLAN.json\n"); print(h)
