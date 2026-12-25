"""Phase IX F1: assemble PHASE9_PLAN.json from the F1 audit outputs. Metadata only.
Usage: .venv/Scripts/python -I scripts/phase9_build_plan.py <repo_root>
"""
import hashlib, json, os, re, sys
import pandas as pd

R = sys.argv[1]; O = os.path.join(R, "runs/phase9_f1")
sha = lambda p: hashlib.sha256(open(os.path.join(R, p), "rb").read()).hexdigest()
A = json.load(open(os.path.join(O, "f1_audit.json")))
q = pd.read_csv(os.path.join(O, "iiot2025_availability_quota.csv"))
att = q[q.fam != "Benign"].copy()
att["cluster"] = att.capture.map(lambda c: "RECON-HOST-DISC" if c.startswith("RECON-HOST-DISC")
                                 else re.sub(r"-PORT-\d+$", "", c))
clusters = att.groupby("fam").cluster.nunique().to_dict()
att[["fam", "capture", "cluster"]].to_csv(os.path.join(O, "iiot2025_capture_clusters.csv"), index=False)

GRID = ["rev_x1_K4", "rev_x3_K4", "rev_x5_K4", "att1of8_x3", "att2of8_x3", "att3of8_x3", "att4of8_x3"]
plan = {
 "phase": "IX", "status": "FROZEN_PENDING_APPROVAL", "frozen_on": "2026-12-20",
 "base_protocol": {"file": "PHASE9_PROTOCOL_v2.md", "sha256": sha("PHASE9_PROTOCOL_v2.md")},
 "engine": {"commit": "123bb36", "hyperparameters": "frozen Phase V/VI values; nothing retuned"},
 "dataset": {
  "source": "IoT-PRISM release 1.3, Zenodo 10.5281/zenodo.24382005 (Noura & Salman, arXiv:2612.10484), CC BY 4.0",
  "files": A["files"], "inner_checksums": A["inner_checksums"],
  "train_dev": "IoT-PRISM CICIoT2023 flow records (grouped train/val/cal roles only)",
  "external_test": "IoT-PRISM CIC IIoT 2025 flow records; never examined by any earlier phase",
  "not_used": ["ciciomt2024_v13.zip (not downloaded)", "CICIoT2023 reserved_test groups (not read)",
               "window records", "dropped/* records", "sample_weight"],
  "capture_independence": {
   "train_vs_test": "different testbeds and years (CIC IoT lab 2023 vs CIC IIoT 2025 DataSense); 0 shared recording names",
   "within_test": f"each recording belongs to exactly one capture ({A['pieces_in_more_than_one_capture']} shared); captures share one testbed and its background network",
   "correlated_captures": "port variants of one attack (e.g. DOS-SYN-FLOOD-PORT-*) and the five RECON-HOST-DISC-* captures come from the same tool on the same testbed; they are distinct recordings, not overlapping partitions, but are not fully independent (see capture_level.sensitivity)",
   "benign": "one benign capture in each dataset: Benign has no capture-level replication"}},
 "features": {
  "rule": "role == feature; exclude tags chain_drift, tool_constant, history_dependent, snaplen_sensitive, superframe_sensitive, offset_sensitive, l2_sensor; exclude group sender_fingerprint. Identifiers (record_id, capture, piece), ground_truth, eval_key, sampling and analysis (capture-wide ctx_all_*, st_*) columns are never inputs.",
  "deviation_from_v2": "tool_constant (identifies the tool, not the attack) and history_dependent (needs up to 60 s; truncated in short recordings) are also excluded; both removals reduce leakage and were decided from the documentation only",
  "count": A["features_kept"], "list_file": "runs/phase9_f1/features_frozen.json",
  "list_sha256_newline_joined": A["features_sha256"],
  "lookahead_1s_kept": A["lookahead_1s_kept"],
  "lookahead_note": "these 2 use up to 1 s after the record; kept because the record itself is a 1-s slice; disclosed as a limitation",
  "constant_feature_rule": "drop any of the 107 that is constant on the frozen training cache; decided once on training rows only, before any test row is read; the dropped list is recorded as an execution note",
  "history_incomplete_filter": "not applied (no history_dependent feature is used)"},
 "labels": {
  "field": "label_behaviour (sender-based, rule-derived; not independently verified)",
  "ciciot2023": {"BENIGN": "Benign", "DDOS-*": "DDoS", "DOS-*": "DoS", "MIRAI-*": "Mirai",
                 "RECON-*, VULNERABILITYSCAN": "Recon", "DICTIONARYBRUTEFORCE": "BruteForce (dev_unknown only)"},
  "iiot2025": {"BENIGN": "Benign", "DDOS-*": "DDoS", "DOS-*": "DoS",
               "MALWARE-MIRAI-SYN-FLOOD, MALWARE-MIRAI-UDP-FLOOD": "Mirai", "RECON-*": "Recon",
               "excluded": "MALWARE-MIRAI-PROPAGATION (no CICIoT2023 counterpart: its Mirai labels are floods only), brute force, web, MITM"},
  "excluded_counts_iiot2025": A["excluded_labels_iiot2025"],
  "dos_ddos_semantics": "IIoT 2025: DoS/DDoS named by the measured number of attacking machines; CICIoT2023: capture names. Disclosed as a label-definition difference."},
 "record_eligibility": {
  "split": "split != gap (gap records left out, as the release instructs); the release's train/test split is otherwise unused: roles come from captures",
  "family_match": "a record is used only if its label family equals its capture's family; background BENIGN records inside attack captures and the 1-5 DOS-* edge records inside DDoS captures are excluded, on both datasets",
  "cross_family_records_dropped_iiot2025": A["cross_family_records_dropped_iiot2025"],
  "weights": "unweighted; sample_weight is not used"},
 "training": {
  "role_mapping_file": "runs/phase9_f1/ciciot2023_role_mapping.csv",
  "role_mapping_sha256": sha("runs/phase9_f1/ciciot2023_role_mapping.csv"),
  "source_assignment": {"file": "data_manifests/ciciot2023_grouped_dev/group_assignment.csv",
                        "sha256": sha("data_manifests/ciciot2023_grouped_dev/group_assignment.csv")},
  "mapping_result": "all 28 frozen groups map 1:1 to IoT-PRISM captures (Benign: 4 Benign_Final pieces); dev_unknown = DictionaryBruteForce",
  "row_caps": {"file": "data_manifests/ciciot2023_grouped_dev/counts.csv",
               "sha256": sha("data_manifests/ciciot2023_grouped_dev/counts.csv")},
  "row_sampling": "unchanged from configs/grouped_dev_protocol.json (sha256 " + sha("configs/grouped_dev_protocol.json") + "): cap split equally over the role's groups; within a group at most 3 recordings (seeded choice), cap split equally; rows uniform without replacement",
  "feasibility": "every role x family has more eligible records than its cap (runs/phase9_f1/ciciot2023_role_feasibility.csv)",
  "reserved_groups_read": False},
 "test_sample": {
  "seed": 9000, "per_class_target": 20000,
  "rule": "per known class, captures sorted by name; equal integer quota (remainder +1 to the first captures in name order); a capture with fewer eligible records than its quota gives all of them and the shortfall is re-split equally over the class's other captures, repeated until no capture is short; if the class has fewer than 20,000 eligible records in total, all are taken. Within a capture: record_ids sorted, numpy default_rng([9000, capture index]) chooses without replacement.",
  "per_class": A["per_class"],
  "insufficient": "Mirai has 16,334 eligible records (2 captures): all are used. DOS-HTTP-FLOOD-PORT-443 (400) is the one short DoS capture.",
  "records": A["test_sample_records"],
  "record_list_file": "runs/phase9_f1/iiot2025_test_sample.csv.gz",
  "record_list_content_sha256": A["test_sample_sha256"],
  "quota_file": "runs/phase9_f1/iiot2025_availability_quota.csv",
  "same_sample_for_every_arm_and_seed": True,
  "prevalence_note": "The test sample is balanced by design (about 20,000 per class, Mirai 16,334). It does not represent natural deployment prevalence, where benign traffic dominates and class shares vary by network. F1_all therefore weights classes equally; precision under realistic prevalence would be lower for rare-attack settings. No prevalence-adjusted metric is part of the confirmatory analysis."},
 "arms": {
  "A0_SC": "--ablation sample-count --clip-mode median --shift-mode off",
  "A1_Q": "--ablation no-consistency --clip-mode median --shift-mode off",
  "A2_C_avg": "--ablation no-quality --clip-mode median --shift-mode off",
  "A3_C_GM": "--ablation no-quality --clip-mode median --reference-mode geomedian_ema --shift-mode off",
  "A4_QC_avg": "--ablation full --clip-mode median --shift-mode off",
  "A5_V2": "--ablation full --clip-mode median --reference-mode geomedian_ema --shift-mode off",
  "B1_GM_orig": "--ablation sample-count --shift-mode off --aggregator geomedian"},
 "seeds": {"first": 3000, "last": 3079, "n": 80, "unit": "training seed; the test sample is fixed"},
 "scenarios": {"attack_grid": GRID, "safety": "clean_K4_8x60"},
 "runs": 7 * 8 * 80,
 "endpoints": {
  "F1_all": "(1/5) sum_{c in K} 2TP_c/(2TP_c+FP_c+FN_c) over all sampled records with true label in K = {Benign, DDoS, DoS, Mirai, Recon}; closed-set argmax over K, no rejection; F1_c = 0 if TP_c = 0; per seed = mean over the 7 grid scenarios",
  "F1_attack": "macro-F1 over {DDoS, DoS, Recon} on records of those classes only; grid mean",
  "safety": "F1_all on clean_K4_8x60",
  "capture_level": "acc_j = share of capture j's sampled records predicted as its true class, averaged over the 80 seeds within an arm; d_j = acc_j(A) - acc_j(B); 73 attack captures"},
 "seed_level_inference": {
  "F1_primary": {"P1": "V2 - SC, F1_all grid mean, H1: delta > +0.01"},
  "F2_secondary_holm_8": {"S1": "Q - SC > +0.01", "S2": "C_GM - SC > +0.01", "S3": "V2 - C_GM > 0",
                          "S4": "C_GM - C_avg > 0", "S5": "V2 - QC_avg > 0", "S6": "V2 - GM_orig > -0.01",
                          "S7": "V2 - SC on clean_K4_8x60 > -0.01", "S8": "V2 - SC on F1_attack > +0.01"},
  "test": "one-sided paired t and sign-flip (200,000 draws), alpha 0.05; both must reject",
  "power": "n = 80 gives 0.80 at +2.5 pp with SD 5.5 pp (planning proxy +3.6 pp, SD 4.6 pp, Phase VI post-hoc); 0.49 at +2.0 pp",
  "scope": "reproducibility over training randomness for this one training split and this one test sample"},
 "capture_level_inference": {
  "F3_holm_3": {"C1": "V2 - SC > 0", "C2": "V2 - C_GM > 0", "C3": "V2 - GM_orig > -0.01"},
  "test": "one-sided Wilcoxon signed-rank over the 73 attack captures (t on d_j as a check)",
  "power": "0.54-0.72 at +2.5 pp (per-capture SD about 9.6 pp)",
  "scope": "generalisation over test captures, conditional on the trained models; never pooled with seed-level results",
  "attack_captures": {"DDoS": 25, "DoS": 37, "Recon": 9, "Mirai": 2},
  "sensitivity": {"description": "pre-specified, descriptive only: Wilcoxon on cluster means, where port variants of one attack and the RECON-HOST-DISC-* captures form one cluster",
                  "clusters_per_family": clusters, "cluster_file": "runs/phase9_f1/iiot2025_capture_clusters.csv"}},
 "descriptive": ["per-scenario and per-class F1", "per-capture d_j", "two-way bootstrap seeds x captures (not inferential)"],
 "missing_runs": "imputed with the worst case for the arm favoured by H1",
 "freeze_sequence": ["F1 audit (this file)", "F2 approval of this plan",
                     "F3 rehearsal on CICIoT2023 development validation only; execution-only fixes recorded as amendments",
                     "F4 main run, scoring, independent verification, analysis as frozen"],
 "analysis_scripts": "not yet written; they will be written and hashed into an amendment before F4 and must implement exactly the endpoints and tests above",
 "stop_rules": ["any hash mismatch with this plan stops the run",
                "no CIC IIoT 2025 feature value is read before F4",
                "no exploratory fallback, re-sampling, re-seeding or endpoint change after any test score is seen",
                "if the rehearsal shows the pipeline cannot run unchanged, stop and report"],
 "audit_script_sha256": sha("scripts/phase9_f1_audit.py"),
 "builder_script_sha256": sha("scripts/phase9_build_plan.py")}
s = json.dumps(plan, indent=1, default=int)
open(os.path.join(R, "PHASE9_PLAN.json"), "w", newline="\n").write(s)
h = hashlib.sha256(s.encode()).hexdigest()
open(os.path.join(R, "PHASE9_PLAN.json.sha256"), "w", newline="\n").write(f"{h}  PHASE9_PLAN.json\n")
print(h, clusters)
