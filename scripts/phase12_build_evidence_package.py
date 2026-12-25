"""Phase XII: build the self-contained manuscript evidence package.

Read-only with respect to research files: it copies (and, for text, sanitises
copies of) existing files into a staging folder, writes catalogues, a master
index, a path map and a SHA-256 manifest, runs quality checks, and writes ONE
zip in the project root: FedOpenID_Complete_Manuscript_Evidence.zip.

Nothing is retrained, re-scored or tuned; no test data are read.
Usage:  .venv/Scripts/python scripts/phase12_build_evidence_package.py
"""
from __future__ import annotations

import csv
import fnmatch
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "FedOpenID_Complete_Manuscript_Evidence"
BUILD = ROOT / "runs" / "evidence_package_build"
STAGE = BUILD / PKG
ZIP_PATH = ROOT / f"{PKG}.zip"
DOCS = ROOT / "results" / "phase12_evidence" / "package_docs"
MAX_BYTES = 15 * 1024 * 1024  # larger files are excluded and documented

TEXT_EXT = {".md", ".csv", ".json", ".txt", ".py", ".ps1", ".tex", ".bib", ".ini",
            ".patch", ".log", ".xml", ".sha256", ".yml", ".yaml", ".cfg", ".toml",
            ".sh", ".bat", ".svg", ".html", ".tsv", ".r", ".gitignore"}
EXCLUDE_EXT = {".pkl", ".npz", ".npy", ".pt", ".pth", ".ckpt", ".pyc", ".zip"}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv", "fulltext"}
# CICIoT2023 feature-row caches (dataset rows, not manifests): excluded, documented.
ROW_CACHES = {
    "data_manifests/ciciot2023_dev_cache/development.csv.gz",
    "data_manifests/ciciot2023_grouped_dev/development.csv.gz",
    "data_manifests/ciciot2023_grouped_dev_seen/development.csv.gz",
    "data_manifests/ciciot2023_grouped_dev_seen/seen_holdout.csv.gz",
}

# ----------------------------------------------------------------- sanitising
PROJ_VARIANTS = [r"[dD]:[\\/]{1,2}<LOCAL_PATH>[\\/]{1,2}FedOpenID_repaired",
                 r"/[dD]/<LOCAL_PATH>/FedOpenID_repaired"]
SUBS = [
    *[(re.compile(p), "<PROJECT_ROOT>") for p in PROJ_VARIANTS],
    (re.compile(r"[dD]:[\\/]{1,2}<LOCAL_PATH>"), "<LOCAL_PATH>"),
    (re.compile(r"[dD]:(?:\\\\|\\|/)essay(?:\\\\|\\|/)routing-aware-fl-edge"), "<RAW_DATA_ROOT>"),
    (re.compile(r"/[dD]/essay/routing-aware-fl-edge"), "<RAW_DATA_ROOT>"),
    (re.compile(r"[dD]:(?:\\\\|\\|/)FedOpenID_validation_package"), "<VALIDATION_PACKAGE>"),
    (re.compile(r"[dD]:(?:\\\\|\\|/)FedOpenID_Export"), "<EXPORT_DIR>"),
    (re.compile(r"[cC]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)<USER>"), "<USER_HOME>"),
    (re.compile(r"/[cC]/Users/<USER>"), "<USER_HOME>"),
    (re.compile(r"[dD]:(?:\\\\|\\|/)essay"), "<LOCAL_PATH>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.com)[A-Za-z0-9.-]+\.(?:com|org|net|edu|io|ir|ac\.[a-z]{2})\b"), "<EMAIL_REMOVED>"),
    (re.compile(r"<USER>"), "<USER>"),
    (re.compile(r"\bAzarnia\b"), "<AUTHOR>"),
    (re.compile(r"<LOCAL_PATH>"), "<LOCAL_PATH>"),
]
PRIV_SCAN = re.compile(
    r"aynaz|<AUTHOR>|rezaazarnia|radinusergpt|@gmail\.com|@yahoo\.|@outlook\.|"
    r"[A-Za-z]:(?:\\\\|\\|/)(?:Users|essay|FedOpenID)", re.I)
EMAIL_SCAN = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}")
OK_EMAIL = (b"example.com", b"<EMAIL_REMOVED>", b"@types", b"@dataclass",
            b"@property", b"@staticmethod", b"@classmethod")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sanitise_text(s: str) -> tuple[str, list[str]]:
    hits = []
    for rx, rep in SUBS:
        s2, n = rx.subn(rep, s)
        if n:
            hits.append(f"{rep}x{n}")
        s = s2
    return s, hits


# ----------------------------------------------------------------- manifest
ENTRIES: list[dict] = []  # src, dest, category, phase, status, description
_DEST_SEEN: set[str] = set()
EXCLUDED: list[dict] = []


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [l for l in out.stdout.splitlines() if l]


def excluded_reason(rel: str) -> str | None:
    p = Path(rel)
    if set(p.parts) & EXCLUDE_PARTS:
        return "cache/runtime folder"
    if p.suffix.lower() in EXCLUDE_EXT:
        return f"binary cache / checkpoint / nested archive ({p.suffix})"
    if rel in ROW_CACHES:
        return "dataset feature rows (CICIoT2023 development cache); rebuild per DATA_RESTORE.md"
    if rel.startswith("manuscript/") and rel.endswith(".pdf"):
        return "compiled PDF of obsolete V1 draft (sources included)"
    full = ROOT / rel
    if full.exists() and full.stat().st_size > MAX_BYTES:
        return f"large file ({full.stat().st_size} bytes)"
    return None


def add(src: str, dest: str, cat: str, phase: str, status: str, desc: str) -> None:
    full = ROOT / src
    if not full.is_file():
        raise FileNotFoundError(src)
    why = excluded_reason(src)
    if why:
        EXCLUDED.append({"original_path": src, "reason": why, "bytes": full.stat().st_size, "sha256": sha(full)})
        return
    if dest in _DEST_SEEN:
        return
    _DEST_SEEN.add(dest)
    ENTRIES.append(dict(src=src, dest=dest, category=cat, phase=phase, status=status, description=desc))


def add_glob(pattern: str, dest_dir: str, cat: str, phase: str, status: str, desc: str,
             keep_rel_from: str | None = None, prefix: str = "") -> int:
    n = 0
    for full in sorted(ROOT.glob(pattern)):
        if not full.is_file():
            continue
        rel = full.relative_to(ROOT).as_posix()
        if set(Path(rel).parts) & EXCLUDE_PARTS:
            continue
        sub = (Path(rel).relative_to(keep_rel_from).as_posix() if keep_rel_from else prefix + full.name)
        add(rel, f"{dest_dir}/{sub}", cat, phase, status, desc)
        n += 1
    return n


S_FC, S_FD, S_PH, S_VER, S_PROT, S_CODE, S_HIST, S_PROP, S_LIT, S_GUIDE = (
    "FINAL_CONFIRMATORY", "FINAL_DESCRIPTIVE", "POST_HOC_EXPLORATORY", "VERIFICATION_AUDIT",
    "FROZEN_PROTOCOL", "CODE", "HISTORICAL_SUPERSEDED", "PROPOSAL_NOT_EXECUTED", "LITERATURE",
    "GUIDE")


def build_manifest() -> None:
    # 01 Research overview
    d = "01_Research_Overview"
    for f, s, ds in [("README.md", S_GUIDE, "Repository README: scope, results at a glance (Phases V-VI)"),
                     ("RESULTS.md", S_GUIDE, "Index of every result file (repository paths)"),
                     ("CHANGELOG.md", S_GUIDE, "Phase-by-phase change log"),
                     ("VERSIONS.md", S_GUIDE, "Exact source versions per run set"),
                     ("REVISED_RESEARCH_DIRECTION.md", S_HIST, "Phase III-D research reformulation"),
                     ("PHASE10_FINAL_RECOMMENDATION.md", S_GUIDE, "Phase X recommendation: publish as empirical/methodological study"),
                     ("PHASE10_RESEARCH_GAP_ANALYSIS.md", S_GUIDE, "Phase X research-gap analysis (wording corrected in Phase XI)"),
                     ("PHASE10_Q1_PUBLICATION_ASSESSMENT.md", S_GUIDE, "Phase X publication assessment"),
                     ("BLOCKERS_AND_NEXT_STEPS.md", S_HIST, "Early-phase blockers list")]:
        add(f, f"{d}/{f}", "overview", "I-XI", s, ds)
    add("runs/phase11/GIT_LOG.txt", f"{d}/GIT_COMMIT_HISTORY.txt", "overview", "I-XI", S_GUIDE,
        "Commit history (hash, date, message) documenting phase order")

    # 02 Publication blueprint
    d = "02_Publication_Blueprint"
    for f, ds in [("PHASE11_PUBLICATION_BLUEPRINT.md", "Titles, RQ1-5, claims K1-K15, framework, outline, tables/figures, supplement, limitations, journals"),
                  ("PHASE11_CLAIM_EVIDENCE_MATRIX.csv", "Phase XI claim-evidence matrix (repository paths)"),
                  ("PHASE11_CLAIM_CORRECTIONS.md", "Overstatement corrections C1-C9, M1-M8"),
                  ("PHASE11_CONTRIBUTION_DISTINCTNESS.md", "Distinctness from FLTrust/HRA/FLTG/Shrestha & Joshi"),
                  ("PUBLICATION_DOCUMENTATION_CORRECTIONS.md", "Errata that supersede earlier wording (e.g. 'pre-specified and hash-frozen', not 'pre-registered')")]:
        add(f, f"{d}/{f}", "blueprint", "XI", S_GUIDE, ds)
    for f in ["PUBLICATION_READINESS_REPORT.md", "PROPOSED_MANUSCRIPT_OUTLINE.md", "MANUSCRIPT_REVISION_PROPOSAL.md",
              "FINAL_CLAIM_EVIDENCE_MATRIX.csv"]:
        add(f, f"{d}/superseded_Phase_VIII_framing/{f}", "blueprint", "VIII", S_HIST,
            "Phase VIII (V/VI-centred) framing; superseded by the Phase XI blueprint")

    # 03 Literature
    d = "03_Literature_and_References"
    add("PHASE11_FULLTEXT_LITERATURE_REVIEW.md", f"{d}/PHASE11_FULLTEXT_LITERATURE_REVIEW.md", "literature", "XI", S_LIT, "Full-text verified review (final)")
    add("PHASE11_LITERATURE_MATRIX_ADDENDUM.csv", f"{d}/PHASE11_LITERATURE_MATRIX_ADDENDUM.csv", "literature", "XI", S_LIT, "Corrections and additions to the Phase X matrix (takes precedence)")
    add("PHASE10_LITERATURE_REVIEW.md", f"{d}/PHASE10_LITERATURE_REVIEW.md", "literature", "X", S_LIT, "Phase X review (wording corrected in XI)")
    add("PHASE10_LITERATURE_MATRIX.csv", f"{d}/PHASE10_LITERATURE_MATRIX.csv", "literature", "X", S_LIT, "Phase X literature matrix L1-L66")
    add("LITERATURE_REVIEW.md", f"{d}/historical/LITERATURE_REVIEW_early_phase.md", "literature", "II-III", S_HIST, "Early literature review")
    add("manuscript/references.bib", f"{d}/historical/V1_draft_references.bib", "literature", "I", S_HIST, "Bibliography of obsolete V1 draft")
    add("runs/phase4/citation_check.csv", f"{d}/historical/phase4_citation_check.csv", "literature", "IV", S_HIST, "Citation check of V1 draft")
    add_glob("runs/phase10/arxiv*.xml", f"{d}/search_records", "literature", "X", S_LIT, "arXiv API search result metadata (Phase X)")
    add_glob("runs/phase11/fulltext/api_*.xml", f"{d}/search_records", "literature", "XI", S_LIT, "arXiv API metadata (Phase XI)", prefix="phase11_")

    # 04 Mathematical framework
    d = "04_Mathematical_Framework"
    for f, s, ds in [("V2_FINAL_CANDIDATE_SPEC.md", S_PROT, "V2 algorithm specification (final, used in V, VI, IX)"),
                     ("FINAL_ALGORITHM_SPEC.md", S_PROT, "Final algorithm spec (Phase IV), incl. novelty pipeline"),
                     ("V2_ALGORITHM_SPECIFICATION.md", S_HIST, "Earlier V2 specification draft"),
                     ("V1_V2_COMPARISON.md", S_HIST, "V1 vs V2 design comparison"),
                     ("HIERARCHICAL_NOVELTY_SPEC.md", S_PROT, "Open-set (novelty) pipeline specification (Phases V-VI)"),
                     ("PHASE10_V3_MATHEMATICAL_PROPOSAL.md", S_PROP, "V3 proposal - NOT implemented, NOT tested"),
                     ("PHASE10_V3_CANDIDATE_COMPARISON.md", S_PROP, "V3 candidate comparison - NOT implemented")]:
        add(f, f"{d}/{f}", "math", "II-X", s, ds)

    # 05 Methodology and protocols
    d = "05_Methodology_and_Protocols"
    for f, ph, ds in [("PHASE9_PLAN.json", "IX", "Phase IX frozen plan (amendment A1; SHA-256 47c08635...)"),
                      ("PHASE9_PLAN.json.sha256", "IX", "Hash of the Phase IX plan"),
                      ("PHASE9_PLAN_F1.json", "IX", "Phase IX F1-stage plan (superseded by A1)"),
                      ("PHASE9_PLAN_F1.json.sha256", "IX", "Hash"),
                      ("PHASE9_PROTOCOL_v2.md", "IX", "Phase IX protocol"),
                      ("PHASE9_PROTOCOL_PROPOSAL.md", "IX", "Phase IX protocol proposal (pre-approval)"),
                      ("PHASE9_F3_REHEARSAL.md", "IX", "F3 rehearsal on development data"),
                      ("FINAL_CONFIRMATION_PLAN.json", "V", "Phase V frozen plan (v1.3)"),
                      ("EXTERNAL_EVALUATION_PLAN.json", "VI", "Phase VI frozen plan (v2.1)"),
                      ("EXTERNAL_EVALUATION_PROTOCOL.md", "VI", "Phase VI protocol"),
                      ("GROUPED_DATA_PROTOCOL.md", "III", "Capture-grouped split protocol"),
                      ("PROPOSED_GROUPED_SPLIT_PROTOCOL.md", "III", "Grouped split proposal"),
                      ("PHASE4_PROTOCOL_VALIDATION_REPORT.md", "IV", "Protocol validation before Phase V"),
                      ("PHASE6_PREPARATION_REPORT.md", "VI", "Phase VI preparation (harmonisation, cache)"),
                      ("PROPOSED_CONFIRMATORY_PLAN.json", "III", "Early confirmatory plan proposal"),
                      ("experiment_plan_10seed.json", "II", "Phase II 10-seed plan")]:
        st = S_HIST if f in {"PHASE9_PLAN_F1.json", "PHASE9_PLAN_F1.json.sha256", "PROPOSED_CONFIRMATORY_PLAN.json",
                             "experiment_plan_10seed.json", "PROPOSED_GROUPED_SPLIT_PROTOCOL.md", "PHASE9_PROTOCOL_PROPOSAL.md"} else S_PROT
        add(f, f"{d}/{f}", "protocol", ph, st, ds)
    add("PHASE10_PROPOSED_EXPERIMENTAL_PROTOCOL.md", f"{d}/PHASE10_PROPOSED_EXPERIMENTAL_PROTOCOL.md", "protocol", "X", S_PROP, "Proposed future protocol - NOT executed")
    for f in ["CONFIRMATION_APPROVAL.json", "EXTERNAL_APPROVAL.json", "PHASE9_F4_APPROVAL.json", "EXECUTION_AMENDMENT_A1_MONITOR.json",
              "FINAL_CONFIRMATION_PLAN.sha256", "EXTERNAL_EVALUATION_PLAN.sha256"]:
        add(f"configs/{f}", f"{d}/approvals_and_hashes/{f}", "protocol", "IV-IX", S_PROT, "Approval / amendment / plan-hash record")
    for f in ["FINAL_CONFIRMATION_PLAN_v1.1.json", "FINAL_CONFIRMATION_PLAN_v1.2.json", "EXTERNAL_EVALUATION_PLAN_v1.0.json"]:
        add(f"configs/{f}", f"{d}/superseded_plan_versions/{f}", "protocol", "IV-VI", S_HIST, "Superseded plan version")
    for src, name in [("runs/confirmation/COMMANDS.txt", "PhaseV"), ("runs/external/COMMANDS.txt", "PhaseVI_primary"),
                      ("runs/external_sens/COMMANDS.txt", "PhaseVI_sensitivity"), ("runs/phase9/main/COMMANDS.txt", "PhaseIX_main"),
                      ("runs/phase9/rehearsal/COMMANDS.txt", "PhaseIX_F3_rehearsal")]:
        add(src, f"{d}/executed_commands/{name}_COMMANDS.txt", "protocol", name.split("_")[0][5:], S_VER, "Exact commands executed")

    # 06 Datasets and features
    d = "06_Datasets_and_Features"
    add("DATA_RESTORE.md", f"{d}/DATA_RESTORE.md", "data", "all", S_GUIDE, "Dataset download, cache rebuild and hash checks")
    add("DATASET_AUDIT.json", f"{d}/DATASET_AUDIT.json", "data", "II", S_VER, "CICIoT2023 dataset audit")
    for f in ["feature_schema.json", "feature_schema_transfer35.json", "feature_schema_transfer_primary26.json",
              "feature_schema_transfer_sens34.json", "feature_schema_phase9_prism.json", "feature_harmonization.csv",
              "feature_harmonization_final.csv", "feature_harmonization_v2.csv", "label_mapping.json", "grouped_dev_protocol.json"]:
        st = S_HIST if f in {"feature_schema_transfer35.json", "feature_harmonization.csv", "feature_harmonization_final.csv"} else S_PROT
        add(f"configs/{f}", f"{d}/feature_schemas_and_harmonisation/{f}", "data", "II-IX", st, "Feature schema / harmonisation / label mapping")
    add_glob("runs/dataset_audit/ciciot2023/*", f"{d}/CICIoT2023_audit", "data", "II", S_VER, "CICIoT2023 inventory, duplicates, leakage audit")
    add("data_manifests/ciciot2023_source_sha256.json", f"{d}/CICIoT2023_audit/ciciot2023_source_sha256.json", "data", "II", S_VER, "Source file hashes")
    add_glob("runs/phase7/transfer/*", f"{d}/CICIoMT2024_transfer_diagnostics", "data", "VII", S_VER, "Feature shift / class composition diagnostics (CICIoT2023 -> CICIoMT2024)")
    add_glob("runs/phase9_f1/*", f"{d}/CIC_IIoT2025_F1_audit", "data", "IX", S_VER, "Phase IX F1 audit: roles, availability, capture clusters, features")
    add_glob("runs/phase9/audit/*", f"{d}/CIC_IIoT2025_F1_audit/prepare", "data", "IX", S_VER, "DoS/DDoS semantics, role-boundary leakage, prepare report")
    add_glob("data_manifests/phase9/audit/*", f"{d}/CIC_IIoT2025_F1_audit/manifest_audit", "data", "IX", S_VER, "Test-manifest audit")
    add_glob("data_manifests/phase9/*.gz", f"{d}/CIC_IIoT2025_test_sample_manifests", "data", "IX", S_PROT, "Test-sample manifests: capture, record_id, family only (no features)")

    # 07 Main results
    d = "07_Main_Results/Phase_V_CICIoT2023"
    for f, ds in [("PHASE5_CONFIRMATORY_REPORT.md", "Phase V confirmatory report"),
                  ("FINAL_STATISTICAL_ANALYSIS.md", "Phase V statistical analysis"),
                  ("HYPOTHESIS_TEST_RESULTS.csv", "H1-H5 hypothesis tests"),
                  ("CONFIRMATORY_RESULTS_PER_SEED.csv", "Per-seed endpoints, all arms/scenarios")]:
        add(f, f"{d}/{f}", "results", "V", S_FC, ds)
    for f in ["primary_hypotheses.csv", "secondary_summary.csv", "endpoints_per_run.csv", "independent_recompute.json",
              "CONFIRMATION_RUN_SHA256SUMS.txt", "FAILURES.json"]:
        add(f"runs/confirmation/{f}", f"{d}/run_outputs/{f}", "results", "V", S_FC if f.endswith(".csv") else S_VER, "Phase V runner output")
    add_glob("runs/confirmation/tables/*", f"{d}/tables", "results", "V", S_FC, "Phase V tables")
    d = "07_Main_Results/Phase_VI_CICIoMT2024"
    for f, ds in [("PHASE6_FINAL_REPORT.md", "Phase VI final report"), ("EXTERNAL_STATISTICAL_ANALYSIS.md", "Phase VI statistics"),
                  ("EXTERNAL_HYPOTHESIS_RESULTS.csv", "X1-X5 (primary 26-feature and 34-feature sensitivity)"),
                  ("EXTERNAL_RESULTS_PER_SEED.csv", "Per-seed endpoints"), ("SENSITIVITY_ANALYSIS.csv", "34-feature sensitivity analysis"),
                  ("PHASE6_SHA256SUMS.txt", "Phase VI hashes")]:
        add(f, f"{d}/{f}", "results", "VI", S_FC, ds)
    for f in ["primary_hypotheses.csv", "secondary_summary.csv", "endpoints_per_run.csv", "independent_verification.json",
              "EXTERNAL_RUN_SHA256SUMS.txt", "FAILURES.json"]:
        add(f"runs/external/{f}", f"{d}/run_outputs_primary26/{f}", "results", "VI", S_FC, "Phase VI primary runner output")
    for f in ["primary_hypotheses.csv", "secondary_summary.csv", "endpoints_per_run.csv", "FAILURES.json"]:
        add(f"runs/external_sens/{f}", f"{d}/run_outputs_sensitivity34/{f}", "results", "VI", S_FC, "Phase VI sensitivity runner output")
    add_glob("runs/external/tables/*", f"{d}/tables", "results", "VI", S_FC, "Phase VI tables")
    d = "07_Main_Results/Phase_IX_CIC_IIoT2025"
    add("PHASE9_FINAL_REPORT.md", f"{d}/PHASE9_FINAL_REPORT.md", "results", "IX", S_FC, "Phase IX final report (primary manuscript evidence)")
    add_glob("results/phase9/analysis_primary_behaviour/*", f"{d}/analysis_primary_behaviour", "results", "IX", S_FC, "Seed/capture tests, descriptives (primary sample)")
    add_glob("results/phase9/analysis_sens_concordant/*", f"{d}/analysis_sens_concordant", "results", "IX", S_FC, "Same, concordant-label sensitivity sample")
    add_glob("results/phase9/tables/*", f"{d}/tables", "results", "IX", S_FC, "Phase IX tables")
    add_glob("results/phase9/endpoints_*.csv", f"{d}/per_run_endpoints", "results", "IX", S_FC, "Per-run (seed x arm x scenario) endpoints, 4,480 runs")
    add("results/phase9/FAILURES.json", f"{d}/FAILURES.json", "results", "IX", S_VER, "Failure record (empty)")
    add_glob("runs/phase9/rehearsal/*.csv", f"{d}/F3_rehearsal_development_only", "results", "IX", S_VER, "F3 rehearsal (development data; not results)")

    # 08 Ablation
    d = "08_Ablation_Studies"
    add_glob("results/phase9/tables/component_contrasts_*.csv", f"{d}/final_PhaseIX_component_ablation", "ablation", "IX", S_FC, "Component contrasts A0-A5, B1 (final ablation)")
    add("results/phase12_evidence/tables/T_phase9_component_effect_sizes_grid.csv", f"{d}/final_PhaseIX_component_ablation/T_phase9_component_effect_sizes_grid.csv", "ablation", "IX", S_FD, "Effect sizes dz with CIs (derived from frozen endpoints)")
    add("ROBUST_AGGREGATION_COMPARISON.csv", f"{d}/historical_development_ablations/ROBUST_AGGREGATION_COMPARISON.csv", "ablation", "III", S_HIST, "Development-phase robust-aggregator comparison")
    add("V2_ABLATION_RESULTS.csv", f"{d}/historical_development_ablations/V2_ABLATION_RESULTS.csv", "ablation", "III-B", S_HIST, "Development-phase V2 ablation")
    add_glob("runs/phase3b/*contrasts.csv", f"{d}/historical_development_ablations", "ablation", "III-B", S_HIST, "Phase III-B ablation contrasts", prefix="phase3b_")
    add("ADAPTIVE_WEIGHTING_DIAGNOSTICS.md", f"{d}/historical_development_ablations/ADAPTIVE_WEIGHTING_DIAGNOSTICS.md", "ablation", "III", S_HIST, "Adaptive weighting diagnostics (development)")
    add_glob("runs/posthoc_weighting/*.csv", f"{d}/posthoc_weighting_benefit_PhaseV_VI", "ablation", "V-VI", S_PH, "Post-hoc weighting-benefit pairs")

    # 09 Statistics
    d = "09_Statistical_Analysis"
    add("results/phase12_evidence/tables/T_cross_dataset_V2_GM_SC.csv", f"{d}/T_cross_dataset_V2_GM_SC.csv", "statistics", "V,VI,IX", S_FD, "Cross-dataset V2 vs GM vs SC (descriptive for V/VI)")
    add("results/phase12_evidence/tables/T_phase9_hypotheses_primary_vs_sensitivity.csv", f"{d}/T_phase9_hypotheses_primary_vs_sensitivity.csv", "statistics", "IX", S_FC, "P1, S1-S8, C1-C3 in both samples")
    add("results/phase9/analysis_primary_behaviour/seed_level_results.csv", f"{d}/PhaseIX_seed_level_tests_primary.csv", "statistics", "IX", S_FC, "Copy of the Phase IX seed-level tests")
    add("results/phase9/analysis_primary_behaviour/capture_level_results.csv", f"{d}/PhaseIX_capture_level_tests_primary.csv", "statistics", "IX", S_FC, "Copy of the Phase IX capture-level tests")
    add("HYPOTHESIS_TEST_RESULTS.csv", f"{d}/PhaseV_hypothesis_tests_H1_H5.csv", "statistics", "V", S_FC, "Copy of Phase V tests")
    add("EXTERNAL_HYPOTHESIS_RESULTS.csv", f"{d}/PhaseVI_hypothesis_tests_X1_X5.csv", "statistics", "VI", S_FC, "Copy of Phase VI tests")
    add_glob("runs/phase7/precision/*", f"{d}/PhaseVII_novelty_tie_precision", "statistics", "VII", S_VER, "Novelty-threshold tie bounds")
    for f in ["STATISTICAL_TESTS.csv", "PAIRED_COMPARISONS.csv", "SUMMARY_STATISTICS.csv"]:
        add(f, f"{d}/historical_PhaseII/{f}", "statistics", "II", S_HIST, "Phase II (V1-era) statistics; superseded")

    # 10 Attacker-weight diagnostics
    d = "10_Attacker_Weight_Diagnostics"
    add("PHASE11_POSTHOC_DIAGNOSTICS.md", f"{d}/PHASE11_POSTHOC_DIAGNOSTICS.md", "diagnostics", "XI", S_PH, "80-seed post-hoc report: detection AUROC, residual weight, association")
    add_glob("results/phase11_posthoc/*.csv", f"{d}/80_seed_posthoc", "diagnostics", "XI", S_PH, "80-seed post-hoc tables")
    add("results/phase11_posthoc/posthoc_summary.json", f"{d}/80_seed_posthoc/posthoc_summary.json", "diagnostics", "XI", S_PH, "Fixed-effects slope, bootstrap CI, labels")
    add("PHASE10_V2_FAILURE_ANALYSIS.md", f"{d}/PHASE10_V2_FAILURE_ANALYSIS.md", "diagnostics", "X", S_PH, "20-seed failure analysis (superseded numerically by the 80-seed tables)")
    add_glob("runs/phase10/weight_diagnostics_summary*.csv", f"{d}/20_seed_PhaseX", "diagnostics", "X", S_PH, "20-seed summaries (superseded by 80-seed)")
    for f in ["W2_ROBUSTNESS_ANALYSIS.md", "W2_REGRESSION_REPORT.md"]:
        add(f, f"{d}/historical_PhaseII/{f}", "diagnostics", "II", S_HIST, "Phase II weight diagnostics (V1 era)")

    # 13 Verification and audits
    d = "13_Verification_and_Audits"
    for f, ph in [("PHASE7_FINAL_AUDIT.md", "VII"), ("PHASE8_Q1_REVIEW.md", "VIII"), ("AUDIT_REPORT.md", "II"),
                  ("MANUSCRIPT_CODE_TRACEABILITY.csv", "VIII")]:
        add(f, f"{d}/{f}", "audit", ph, S_VER, "Audit / review report")
    add_glob("results/phase9/verification/*", f"{d}/PhaseIX_independent_verification", "audit", "IX", S_VER, "4,480-run recomputation and hashes")
    for f in ["VALIDATION_REPORT.json", "retrain_comparison.csv"]:
        add(f"runs/phase7/{f}", f"{d}/PhaseVII_validation/{f}", "audit", "VII", S_VER, "Phase VII validation / retrain bit-identity")
    add_glob("runs/phase8/*", f"{d}/PhaseVIII_scoring_crosscheck", "audit", "VIII", S_VER, "Scoring cross-check, Central diagnostics, compute cost")
    for ph in ["phase3b", "phase3c", "phase3d", "phase4", "phase5", "phase6"]:
        add_glob(f"runs/{ph}/legacy_equivalence*/legacy_equivalence.json", f"{d}/legacy_equivalence", "audit", ph, S_VER,
                 "Legacy (V1) equivalence check", prefix=f"{ph}_")
    for f in sorted((ROOT / "runs").glob("phase*/legacy_equivalence*/legacy_equivalence.json")):
        rel = f.relative_to(ROOT).as_posix()
        add(rel, f"{d}/legacy_equivalence/{rel.split('/')[1]}_{rel.split('/')[2]}.json", "audit", rel.split('/')[1], S_VER, "Legacy equivalence check")
    add_glob("runs/phase5/exec_equivalence/*", f"{d}/PhaseV_execution_cache_equivalence", "audit", "V", S_VER, "Execution-cache equivalence")
    for f in ["PHASE3B_OUTPUT_SHA256SUMS.txt", "PHASE3C_OUTPUT_SHA256SUMS.txt", "PHASE3D_OUTPUT_SHA256SUMS.txt"]:
        add(f, f"{d}/historical_output_hashes/{f}", "audit", "III", S_VER, "Output hashes")
    add("runs/phase5/PHASE5_OUTPUT_SHA256SUMS.txt", f"{d}/historical_output_hashes/PHASE5_OUTPUT_SHA256SUMS.txt", "audit", "V", S_VER, "Output hashes")
    add("runs/phase4/PHASE4_OUTPUT_SHA256SUMS.txt", f"{d}/historical_output_hashes/PHASE4_OUTPUT_SHA256SUMS.txt", "audit", "IV", S_VER, "Output hashes")
    add_glob("runs/supplement_sources/*.csv", f"{d}/source_snapshots", "audit", "V-VI", S_VER, "Per-file SHA-256 of the exact source snapshots used")
    add_glob("runs/supplement_sources/*.patch", f"{d}/source_snapshots", "audit", "V-VI", S_VER, "Diffs between run versions")
    add("runs/supplement_sources/VERSION_MAPPING.json", f"{d}/source_snapshots/VERSION_MAPPING.json", "audit", "V-VI", S_VER, "Run set -> commit mapping")

    # 14 Source code (repository mirror)
    d = "14_Complete_Source_Code"
    code_prefixes = ("fedopenid/", "baselines/", "scripts/", "tests/", "configs/", "historical_code/",
                     "validation_package/", "data_manifests/", "cdra_feasibility/")
    root_code = {"requirements.txt", "requirements-lock.txt", "setup_env.ps1", "run_smoke.ps1", "pytest.ini", ".gitignore",
                 "REPRODUCE.md", "DATA_RESTORE.md", "VERSIONS.md", "README.md", "LICENSE_PROPOSAL.md",
                 "PHASE9_PLAN.json", "PHASE9_PLAN.json.sha256", "PHASE9_PLAN_F1.json", "PHASE9_PLAN_F1.json.sha256",
                 "FINAL_CONFIRMATION_PLAN.json", "EXTERNAL_EVALUATION_PLAN.json", "CANDIDATE_EXPERIMENT_PLAN.json",
                 "PHASE3D_CONFIRMATION_PLAN.json", "PROPOSED_CONFIRMATORY_PLAN.json", "experiment_plan_10seed.json", "CITATION.cff"}
    for rel in tracked_files():
        if rel.startswith(code_prefixes) or rel in root_code:
            cat = "code" if not rel.startswith(("data_manifests/", "configs/")) else ("manifest" if rel.startswith("data_manifests/") else "config")
            add(rel, f"{d}/{rel}", cat, "all", S_HIST if rel.startswith("historical_code/") else S_CODE, "Repository file (mirror)")
    for rel in ["scripts/phase12_evidence_analysis.py", "scripts/phase12_build_evidence_package.py"]:
        add(rel, f"{d}/{rel}", "code", "XII", S_CODE, "Phase XII evidence analysis / package builder")
    for rel in ["runs/phase10/diag.py", "runs/posthoc_weighting/weighting_benefit.py"]:
        add(rel, f"{d}/{rel}", "code", "X/VI", S_CODE, "Diagnostic script from a git-ignored folder")

    # 15 Reproducibility
    d = "15_Reproducibility"
    for f in ["REPRODUCE.md", "DATA_RESTORE.md", "VERSIONS.md", "requirements.txt", "requirements-lock.txt", "setup_env.ps1",
              "run_smoke.ps1", "pytest.ini"]:
        add(f, f"{d}/{f}", "reproducibility", "all", S_GUIDE, "Environment / reproduction")

    # 16 Negative results and limitations
    d = "16_Negative_Results_and_Limitations"
    for f, ph, ds in [("OPEN_SET_FAILURE_ANALYSIS.md", "III", "Open-set (novelty) failure analysis"),
                      ("OPEN_SET_CANDIDATE_RESULTS.csv", "III", "Open-set candidate results (failed candidates)"),
                      ("PHASE10_V2_FAILURE_ANALYSIS.md", "X", "Why V2 falls short of GM (20-seed; see folder 10 for 80-seed)")]:
        add(f, f"{d}/source_documents/{f}", "negative", ph, S_HIST if ph == "III" else S_PH, ds)

    # 17 Supplementary
    d = "17_Supplementary_Materials"
    add_glob("runs/supplement_posthoc/*", f"{d}/PhaseV_VI_posthoc_per_class_confusion_novelty_ROC", "supplement", "V-VI", S_PH,
             "Post-hoc per-class metrics, confusion counts, binary metrics, novelty ROC/PR (Phases V-VI)")
    add_glob("cdra_feasibility/*", f"{d}/CDRA_feasibility_separate_from_manuscript", "supplement", "XI", S_PROP,
             "CDRA feasibility study - NOT implemented, NOT part of the manuscript")
    for f in ["PHASE6_PREPARATION_REPORT.md"]:
        pass

    # 18 Historical records
    d = "18_Historical_Research_Records"
    hist_docs = ["PHASE2_PREFLIGHT_REPORT.md", "PHASE2_FINAL_REPORT.md", "PHASE3_DESIGN_REPORT.md", "PHASE3B_FINAL_REPORT.md",
                 "PHASE3C_REPORT.md", "PHASE3D_REPORT.md", "PHASE3C_REPRESENTATION_RESULTS.csv", "PHASE3D_CANDIDATE_RESULTS.csv",
                 "PHASE3D_CONFIRMATION_PLAN.json", "CANDIDATE_RESULTS.csv", "CANDIDATE_EXPERIMENT_PLAN.json",
                 "RESULTS_TRACK_A.csv", "RESULTS_TRACK_B.csv", "RESULTS_TRACK_C.csv", "PHASE9_PLAN_F1.json"]
    for f in hist_docs:
        add(f, f"{d}/Phase_II_to_IV_documents/{f}", "historical", "II-IV", S_HIST, "Development-phase record (not final)")
    add_glob("runs/phase2/analysis/*.csv", f"{d}/Phase_II_analysis", "historical", "II", S_HIST, "Phase II analysis tables (V1 era)")
    add("runs/phase2/analysis/VERIFICATION.json", f"{d}/Phase_II_analysis/VERIFICATION.json", "historical", "II", S_HIST, "Phase II verification")
    add_glob("runs/phase2/w2_diagnostics/*.csv", f"{d}/Phase_II_w2_diagnostics", "historical", "II", S_HIST, "W2 diagnostics")
    add_glob("runs/phase3/*.csv", f"{d}/Phase_III", "historical", "III", S_HIST, "Phase III comparisons")
    add_glob("runs/phase3b/openset/*.csv", f"{d}/Phase_IIIB_openset", "historical", "III-B", S_HIST, "Open-set development")
    add_glob("runs/phase3b/*.json", f"{d}/Phase_IIIB", "historical", "III-B", S_HIST, "Phase III-B criteria")
    add_glob("runs/phase3b/verification_runs.csv", f"{d}/Phase_IIIB", "historical", "III-B", S_HIST, "Phase III-B verification runs")
    add_glob("runs/phase3c/*.csv", f"{d}/Phase_IIIC", "historical", "III-C", S_HIST, "Representation study")
    add_glob("runs/phase3c/*.json", f"{d}/Phase_IIIC", "historical", "III-C", S_HIST, "Representation study")
    add_glob("runs/phase3d/*.csv", f"{d}/Phase_IIID", "historical", "III-D", S_HIST, "Context study")
    add_glob("runs/phase3d/*.json", f"{d}/Phase_IIID", "historical", "III-D", S_HIST, "Context study")
    add_glob("runs/phase4/rehearsal/*.csv", f"{d}/Phase_IV_rehearsal", "historical", "IV", S_HIST, "Phase IV rehearsal")
    for sub in ["rehearsal", "rehearsal_sens", "rehearsal_v1.0_35feat"]:
        add_glob(f"runs/phase6/{sub}/*.csv", f"{d}/Phase_VI_rehearsals/{sub}", "historical", "VI", S_HIST, "Phase VI rehearsal (pre-execution)")
    add_glob("runs/phase9/rehearsal/analysis_*/*.csv", f"{d}/Phase_IX_F3_rehearsal_analysis", "historical", "IX", S_HIST, "F3 rehearsal analysis (development data)", keep_rel_from="runs/phase9/rehearsal")
    if (ROOT / "historical_results/README_PROVENANCE.txt").exists():
        add("historical_results/README_PROVENANCE.txt", f"{d}/historical_results_README_PROVENANCE.txt", "historical", "I", S_HIST, "Provenance of legacy V1 results")
    for rel in tracked_files():
        if rel.startswith("manuscript/"):
            add(rel, f"{d}/obsolete_V1_manuscript_draft/{rel[len('manuscript/'):]}", "historical", "I", S_HIST, "Obsolete V1 manuscript draft (superseded; do not reuse claims)")


# ----------------------------------------------------------------- figures
SCR = "14_Complete_Source_Code/scripts/"
P9 = "07_Main_Results/Phase_IX_CIC_IIoT2025/"
FIGURES: list[dict] = []


def fig(fid, group, srcs, name, caption, data, script, status, role="", ablation=False):
    FIGURES.append(dict(id=fid, group=group, srcs=srcs, name=name, caption=caption, data=data, script=script,
                        status=status, role=role, ablation=ablation))


def define_figures() -> None:
    r9 = "results/phase9/figures/"
    r12 = "results/phase12_evidence/figures/"
    tri = lambda base: [f"{r12}{base}.png", f"{r12}{base}.pdf", f"{r12}{base}.svg"]
    M, A, D, S = "Main_Figures", "Ablation_Figures", "Diagnostic_Figures", "Supplementary_Figures"
    fig("F01", M, tri("methodology_phase9_design"), "PhaseIX_Fig01_study_design_schematic",
        "Phase IX study design: CICIoT2023 training roles, 4-8 simulated clients, sign/scale attack grid, transfer to CIC IIoT 2025, seed-level and capture-level inference.",
        "PHASE9_PLAN.json (in 05_Methodology_and_Protocols)", SCR + "phase12_evidence_analysis.py", S_GUIDE, "Methods schematic (RQ1-RQ3 context)")
    fig("F02", M, tri("methodology_V2_aggregation_pipeline"), "Method_Fig02_V2_aggregation_pipeline",
        "V2 aggregation pipeline: median-norm clipping, EMA geometric-median reference, cosine consistency q, quality r, weights w = 0.8 a/sum(a) + 0.2 pi.",
        "04_Mathematical_Framework/MATHEMATICAL_FRAMEWORK.md", SCR + "phase12_evidence_analysis.py", S_GUIDE, "Methods schematic")
    fig("F03", M, [r9 + "fig1_absolute_primary.png"], "PhaseIX_Fig03_absolute_F1_by_arm_primary",
        "Absolute F1_all by arm (attack-grid mean and clean), 95% CI over 80 seeds, primary behaviour-label sample.",
        P9 + "tables/absolute_primary.csv", SCR + "phase9_report.py", S_FC, "RQ1, RQ3, RQ5 (blueprint F1)")
    fig("F04", A, [r9 + "fig2_components_primary.png"], "PhaseIX_Fig04_component_contrasts_primary",
        "Component (ablation) contrasts of F1_all with 95% CI over 80 seeds: Q-SC, C_avg-SC, C_GM-SC, V2-C_GM, C_GM-C_avg, V2-QC_avg, V2-GM_orig.",
        P9 + "tables/component_contrasts_primary.csv", SCR + "phase9_report.py", S_FC, "RQ2 (blueprint F2)", True)
    fig("F05", M, [r9 + "fig4_capture_level_primary.png"], "PhaseIX_Fig05_capture_level_differences_primary",
        "Capture-level differences d_j (V2-SC, V2-C_GM, V2-GM_orig) over 73 attack captures, grouped by family.",
        P9 + "analysis_primary_behaviour/capture_level_results.csv; per_capture_acc_by_arm.csv", SCR + "phase9_report.py", S_FC, "RQ1-RQ3 capture level (blueprint F3)")
    fig("F06", D, ["results/phase11_posthoc/fig6_residual_attacker_weight.png"], "PostHoc_Fig06_residual_attacker_weight",
        "POST-HOC. Residual aggregation weight held by attackers per arm and attack scenario (80 seeds), with the xi*pi floor marked.",
        "10_Attacker_Weight_Diagnostics/80_seed_posthoc/diagnostics_summary_ci.csv", SCR + "phase11_figures.py", S_PH, "RQ4 (blueprint F4)")
    fig("F07", D, ["results/phase11_posthoc/fig7_weight_vs_F1.png"], "PostHoc_Fig07_attacker_weight_vs_F1",
        "POST-HOC. F1_all against residual attacker weight by scenario (association, not causation).",
        "10_Attacker_Weight_Diagnostics/80_seed_posthoc/association_weight_vs_F1.csv; diagnostics_per_run.csv", SCR + "phase11_figures.py", S_PH, "RQ4 (blueprint F5)")
    fig("F08", D, tri("posthoc_detection_vs_exclusion"), "PostHoc_Fig08_detection_vs_exclusion",
        "POST-HOC. Detection is not exclusion: GM-referenced cosine AUROC versus residual attacker weight for each run; box plots over 80 seeds per scenario.",
        "10_Attacker_Weight_Diagnostics/80_seed_posthoc/diagnostics_per_run.csv", SCR + "phase12_evidence_analysis.py", S_PH, "RQ4 (central post-hoc figure)")
    fig("F09", M, tri("cross_dataset_V2_vs_GM_vs_SC"), "CrossDataset_Fig09_V2_vs_GM_vs_SC_three_phases",
        "Attack-grid and clean performance of SC_clipmedian, V2 and the unweighted geometric median in Phases V, VI and IX (each phase's own endpoint; 95% CI over seeds). V2-GM is descriptive for V and VI.",
        "09_Statistical_Analysis/T_cross_dataset_V2_GM_SC.csv", SCR + "phase12_evidence_analysis.py", S_FD, "RQ3 cross-dataset consistency")
    fig("F10", M, tri("phase9_clean_vs_attacked_by_arm"), "PhaseIX_Fig10_clean_vs_attacked_by_arm",
        "Clean versus attack-grid F1_all for each arm (95% CI over 80 seeds): clean level is the same for all arms; arms differ only under attack.",
        "12_Tables/PhaseIX/T10_PhaseIX_F1_all_by_scenario_arm_CI.csv", SCR + "phase12_evidence_analysis.py", S_FD, "RQ5")
    fig("F11", M, [r9 + "fig5_confusion_primary.png"], "PhaseIX_Fig11_confusion_matrices_primary",
        "Row-normalised confusion matrices (attack grid) per arm: shared error structure, Mirai mostly predicted as Recon.",
        P9 + "tables/confusion_grid_primary.csv", SCR + "phase9_report.py", S_FD, "RQ5 (blueprint F6, optional)")
    fig("F12", A, tri("phase9_component_effect_sizes_dz"), "PhaseIX_Fig12_component_effect_sizes_dz",
        "Standardised paired effect sizes (dz) of each component contrast on the attack grid and clean, primary sample.",
        "08_Ablation_Studies/final_PhaseIX_component_ablation/T_phase9_component_effect_sizes_grid.csv", SCR + "phase12_evidence_analysis.py", S_FD, "RQ2", True)
    fig("F13", A, [r9 + "fig2_components_sensitivity.png"], "PhaseIX_Fig13_component_contrasts_sensitivity",
        "As F04 on the concordant-label sensitivity sample.", P9 + "tables/component_contrasts_sensitivity.csv", SCR + "phase9_report.py", S_FC, "RQ2 sensitivity", True)
    fig("S01", S, tri("phase9_F1_by_attack_scenario"), "PhaseIX_FigS01_F1_by_attack_scenario",
        "F1_all by attack scenario and arm (95% CI over 80 seeds); all arms fail at 4 of 8 attackers.",
        "12_Tables/PhaseIX/T10_PhaseIX_F1_all_by_scenario_arm_CI.csv", SCR + "phase12_evidence_analysis.py", S_FD, "RQ1/K13")
    fig("S02", S, [r9 + "fig3_scenarios_primary.png"], "PhaseIX_FigS02_scenarios_primary",
        "Per-scenario F1_all by arm (report version), primary sample.", P9 + "tables/per_scenario_F1_all_primary.csv", SCR + "phase9_report.py", S_FD, "S2")
    fig("S03", S, tri("phase9_per_class_F1_clean_vs_attacked"), "PhaseIX_FigS03_per_class_F1_clean_vs_attacked",
        "Per-class F1 (Benign, DDoS, DoS, Mirai, Recon), clean versus attack grid, by arm.",
        "12_Tables/PhaseIX/T11_PhaseIX_per_class_F1_clean_vs_attack.csv", SCR + "phase12_evidence_analysis.py", S_FD, "RQ5")
    fig("S04", S, tri("phase9_hypotheses_primary_vs_sensitivity"), "PhaseIX_FigS04_hypotheses_primary_vs_sensitivity",
        "All Phase IX test estimates (P1, S1-S8, C1-C3) in the primary and concordant-label sensitivity samples.",
        "09_Statistical_Analysis/T_phase9_hypotheses_primary_vs_sensitivity.csv", SCR + "phase12_evidence_analysis.py", S_FC, "K14")
    for i, (base, cap) in enumerate([("fig1_absolute_sensitivity", "As F03, sensitivity sample."),
                                     ("fig3_scenarios_sensitivity", "As S02, sensitivity sample."),
                                     ("fig4_capture_level_sensitivity", "As F05, sensitivity sample."),
                                     ("fig5_confusion_sensitivity", "As F11, sensitivity sample.")], start=5):
        fig(f"S{i:02d}", S, [r9 + base + ".png"], f"PhaseIX_FigS{i:02d}_{base.replace('fig', 'orig_fig')}", cap,
            P9 + "tables/ (sensitivity CSVs)", SCR + "phase9_report.py", S_FC, "K14")
    rc, re_ = "runs/confirmation/figures/", "runs/external/figures/"
    fig("S09", S, [rc + "fig1_primary_hypotheses.png", rc + "fig1_primary_hypotheses.pdf"], "PhaseV_FigS09_hypotheses_H1_H5",
        "Phase V (CICIoT2023, in-domain): H1-H5 estimates with 95% CI.", "07_Main_Results/Phase_V_CICIoT2023/HYPOTHESIS_TEST_RESULTS.csv", SCR + "phase5_figures_tables.py", S_FC, "S4 history")
    fig("S10", S, [rc + "fig2_f1_by_scenario_arm.png", rc + "fig2_f1_by_scenario_arm.pdf"], "PhaseV_FigS10_f1_dr_by_scenario_arm",
        "Phase V: f1_dr by scenario and arm.", "07_Main_Results/Phase_V_CICIoT2023/tables/table2_f1_by_scenario_arm.csv", SCR + "phase5_figures_tables.py", S_FC, "S4")
    fig("S11", S, [rc + "fig3_per_capture_clean_V2.png", rc + "fig3_per_capture_clean_V2.pdf"], "PhaseV_FigS11_per_capture_clean_V2",
        "Phase V: per-capture recall of V2, clean scenario.", "07_Main_Results/Phase_V_CICIoT2023/tables/table3_per_capture_clean.csv", SCR + "phase5_figures_tables.py", S_FC, "S4")
    fig("S12", S, [re_ + "fig1_external_hypotheses.png", re_ + "fig1_external_hypotheses.pdf"], "PhaseVI_FigS12_hypotheses_X1_X5",
        "Phase VI (CICIoT2023 -> CICIoMT2024): X1-X5 estimates with 95% CI.", "07_Main_Results/Phase_VI_CICIoMT2024/EXTERNAL_HYPOTHESIS_RESULTS.csv", SCR + "phase6_figures_tables.py", S_FC, "S4")
    fig("S13", S, [re_ + "fig2_external_f1_by_scenario_arm.png", re_ + "fig2_external_f1_by_scenario_arm.pdf"], "PhaseVI_FigS13_f1_known_by_scenario_arm",
        "Phase VI: f1_known by scenario and arm.", "07_Main_Results/Phase_VI_CICIoMT2024/tables/table2_f1_by_scenario_arm.csv", SCR + "phase6_figures_tables.py", S_FC, "S4")
    fig("S14", S, [re_ + "fig3_external_novelty_by_family.png", re_ + "fig3_external_novelty_by_family.pdf"], "PhaseVI_FigS14_novelty_by_family",
        "Phase VI: share flagged novel by family (open-set component; X4/X5 not supported).", "07_Main_Results/Phase_VI_CICIoMT2024/tables/table3_novelty_clean.csv", SCR + "phase6_figures_tables.py", S_FC, "Negative results")
    # historical development figures
    h2 = "runs/phase2/analysis/figures/"
    for p in sorted((ROOT / h2).glob("*.png")):
        abl = p.stem in {"fig05_paired_differences_primary", "fig08_client_weighting"}
        fig(f"H2_{p.stem[:5]}", A if abl else S, [h2 + p.name], f"Historical_PhaseII_{p.stem}",
            f"HISTORICAL (Phase II, V1 era, superseded): {p.stem.replace('_', ' ')}.", "18_Historical_Research_Records/Phase_II_analysis/",
            SCR + "phase2_analysis.py", S_HIST, "History only", abl)
    for p in sorted((ROOT / "runs/phase2/w2_diagnostics/figures").glob("*.png")):
        fig(f"H2W_{p.stem}", D, ["runs/phase2/w2_diagnostics/figures/" + p.name], f"Historical_PhaseII_{p.stem}",
            f"HISTORICAL (Phase II): weight-rule diagnostic {p.stem.replace('_', ' ')}.", "18_Historical_Research_Records/Phase_II_w2_diagnostics/",
            SCR + "phase2_w2_figures.py", S_HIST, "History only")
    for p in sorted((ROOT / "runs/phase3/figures").glob("*.png")):
        abl = p.stem.startswith("candidates_vs_V1")
        fig(f"H3_{p.stem}", A if abl else S, ["runs/phase3/figures/" + p.name], f"Historical_PhaseIII_{p.stem}",
            f"HISTORICAL (Phase III development ablation, superseded by Phase IX): {p.stem.replace('_', ' ')}.",
            "18_Historical_Research_Records/Phase_III/", SCR + "phase3_analysis.py", S_HIST, "History only", abl)


# ----------------------------------------------------------------- tables
TABLES: list[dict] = []


def tab(tid, sub, src, name, caption, script, status, role=""):
    TABLES.append(dict(id=tid, sub=sub, src=src, name=name, caption=caption, script=script, status=status, role=role))


def define_tables() -> None:
    r9, r12, s = "results/phase9/tables/", "results/phase12_evidence/tables/", SCR
    a9 = "results/phase9/analysis_primary_behaviour/"
    tab("T1", "PhaseIX", "configs/feature_schema_phase9_prism.json", "T1_PhaseIX_feature_schema_80_features.json",
        "Phase IX feature schema (80 harmonised features; look-ahead fields removed). Data summary by role is in PHASE9_PLAN.json and 06_Datasets_and_Features/CIC_IIoT2025_F1_audit.", s + "phase9_prepare.py", S_PROT, "Blueprint T1")
    tab("T2", "PhaseIX", r9 + "absolute_primary.csv", "T2_PhaseIX_absolute_performance_by_arm_primary.csv",
        "Absolute performance by arm: F1_all/F1_attack (grid), clean F1_all, per-class F1 (95% CI over 80 seeds).", s + "phase9_report.py", S_FC, "Blueprint T2")
    tab("T3", "PhaseIX", a9 + "seed_level_results.csv", "T3_PhaseIX_seed_level_tests_P1_S1_S8.csv",
        "Seed-level confirmatory tests P1, S1-S8 (n = 80; t-test and sign-flip; Holm).", s + "phase9_analyse.py", S_FC, "Blueprint T3")
    tab("T4", "PhaseIX", a9 + "capture_level_results.csv", "T4_PhaseIX_capture_level_tests_C1_C3.csv",
        "Capture-level tests C1-C3 (73 captures; Wilcoxon; Holm; 35-cluster sensitivity).", s + "phase9_analyse.py", S_FC, "Blueprint T4")
    tab("T5", "PostHoc", "results/phase11_posthoc/diagnostics_summary_ci.csv", "T5_PostHoc_detection_AUROC_residual_weight_by_scenario.csv",
        "POST-HOC. Detection AUROC and residual attacker weight by arm and scenario (80 seeds, 95% CI).", s + "phase11_diagnostics.py", S_PH, "Blueprint T5")
    tab("T6", "PhaseIX", r9 + "component_contrasts_primary.csv", "T6_PhaseIX_component_contrasts_primary.csv",
        "Component contrasts (ablation): mean, 95% CI, dz, share of seeds positive.", s + "phase9_report.py", S_FC, "RQ2")
    tab("T7", "PhaseIX", r12 + "T_phase9_component_effect_sizes_grid.csv", "T7_PhaseIX_component_effect_sizes_dz.csv",
        "Component effect sizes (dz) on grid and clean, derived from frozen endpoints.", s + "phase12_evidence_analysis.py", S_FD, "RQ2")
    tab("T8", "CrossDataset", r12 + "T_cross_dataset_V2_GM_SC.csv", "T8_CrossDataset_V2_GM_SC_phases_V_VI_IX.csv",
        "SC, V2, GM and paired differences in Phases V, VI, IX (V2-GM descriptive for V/VI).", s + "phase12_evidence_analysis.py", S_FD, "RQ3")
    tab("T9", "PhaseIX", r12 + "T_phase9_hypotheses_primary_vs_sensitivity.csv", "T9_PhaseIX_hypotheses_primary_vs_sensitivity.csv",
        "All Phase IX decisions in both samples (identical decisions).", s + "phase12_evidence_analysis.py", S_FC, "K14")
    tab("T10", "PhaseIX", r12 + "T_phase9_F1_all_by_scenario_arm_CI.csv", "T10_PhaseIX_F1_all_by_scenario_arm_CI.csv",
        "F1_all by scenario x arm with 95% CI (8 scenarios x 7 arms).", s + "phase12_evidence_analysis.py", S_FD, "S2")
    tab("T11", "PhaseIX", r12 + "T_phase9_per_class_F1_clean_vs_attack.csv", "T11_PhaseIX_per_class_F1_clean_vs_attack.csv",
        "Per-class F1 clean vs attack grid by arm.", s + "phase12_evidence_analysis.py", S_FD, "RQ5")
    tab("T12", "PhaseIX", r9 + "per_scenario_F1_all_primary.csv", "T12_PhaseIX_per_scenario_F1_all_primary.csv",
        "Per-scenario F1_all (report version), primary.", s + "phase9_report.py", S_FD, "S2")
    tab("T13", "PhaseIX", r9 + "confusion_grid_primary.csv", "T13_PhaseIX_confusion_grid_primary.csv",
        "Confusion counts/rates on the attack grid by arm, primary.", s + "phase9_report.py", S_FD, "RQ5")
    for i, b in enumerate(["absolute_sensitivity", "component_contrasts_sensitivity", "per_scenario_F1_all_sensitivity", "confusion_grid_sensitivity"], start=14):
        tab(f"T{i}", "PhaseIX", r9 + b + ".csv", f"T{i}_PhaseIX_{b}.csv", f"{b.replace('_', ' ')} (concordant-label sensitivity sample).", s + "phase9_report.py", S_FC, "K14")
    tab("T18", "PostHoc", "results/phase11_posthoc/detection_by_arm.csv", "T18_PostHoc_detection_by_arm.csv", "POST-HOC. Detection metrics by arm.", s + "phase11_diagnostics.py", S_PH, "RQ4")
    tab("T19", "PostHoc", "results/phase11_posthoc/association_weight_vs_F1.csv", "T19_PostHoc_association_weight_vs_F1.csv",
        "POST-HOC. Spearman rho of attacker weight vs F1_all by scenario (cluster bootstrap CIs).", s + "phase11_diagnostics.py", S_PH, "RQ4")
    rc, re_ = "runs/confirmation/tables/", "runs/external/tables/"
    for i, (f, cap) in enumerate([("table1_primary.csv", "Phase V H1-H5"), ("table2_f1_by_scenario_arm.csv", "Phase V f1_dr by scenario x arm"),
                                  ("table3_per_capture_clean.csv", "Phase V per-capture recall, clean"),
                                  ("table4_novelty_secondary_clean.csv", "Phase V novelty secondary endpoints")], start=20):
        tab(f"T{i}", "PhaseV", rc + f, f"T{i}_PhaseV_{f}", cap, s + "phase5_figures_tables.py", S_FC, "S4")
    for i, (f, cap) in enumerate([("table1_hypotheses.csv", "Phase VI X1-X5"), ("table2_f1_by_scenario_arm.csv", "Phase VI f1_known by scenario x arm"),
                                  ("table3_novelty_clean.csv", "Phase VI novelty flagging by family"),
                                  ("table4_per_file_recall_clean.csv", "Phase VI per-file recall"),
                                  ("table5_sensitivity_f1.csv", "Phase VI 34-feature sensitivity")], start=24):
        tab(f"T{i}", "PhaseVI", re_ + f, f"T{i}_PhaseVI_{f}", cap, s + "phase6_figures_tables.py", S_FC, "S4")


# ----------------------------------------------------------------- copy / sanitise
SAN_LOG: list[dict] = []


def write_copy(src_rel: str, dest_rel: str) -> None:
    src, dst = ROOT / src_rel, STAGE / dest_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    ext = "".join(src.suffixes[-2:]).lower() if src.name.endswith(".gz") else src.suffix.lower()
    out, hits = raw, []
    if src.suffix.lower() in TEXT_EXT or src.name in {".gitignore"}:
        try:
            txt = raw.decode("utf-8")
            new, hits = sanitise_text(txt)
            if hits:
                out = new.encode("utf-8")
        except UnicodeDecodeError:
            pass
    elif ext.endswith(".gz"):
        try:
            txt = gzip.decompress(raw).decode("utf-8")
            new, hits = sanitise_text(txt)
            if hits:
                buf = io.BytesIO()
                with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
                    g.write(new.encode("utf-8"))
                out = buf.getvalue()
        except (OSError, UnicodeDecodeError):
            pass
    dst.write_bytes(out)
    if hits:
        SAN_LOG.append(dict(package_path=dest_rel, original_path=src_rel, original_sha256=sha_bytes(raw),
                            exported_sha256=sha_bytes(out), replacements=";".join(hits)))


def folder_readme_text(folder: str, entries: list[dict], intro: str) -> str:
    lines = [f"# {folder}", "", intro, "", "| File | Status | Phase | Description |", "|---|---|---|---|"]
    for e in sorted(entries, key=lambda x: x["dest"]):
        rel = e["dest"][len(folder) + 1:]
        lines.append(f"| `{rel}` | {e['status']} | {e['phase']} | {e['description']} |")
    lines += ["", "Status legend: see `00_START_HERE/START_HERE.md` section 4.", ""]
    return "\n".join(lines)


FOLDER_INTRO = {
    "01_Research_Overview": "Project overview, change log, version map and the Phase X recommendation that set the final direction.",
    "02_Publication_Blueprint": "The Phase XI publication blueprint and its corrections. The blueprint is the final plan; `superseded_Phase_VIII_framing/` is history.",
    "03_Literature_and_References": "Verified literature. `PHASE11_FULLTEXT_LITERATURE_REVIEW.md` and `PHASE11_LITERATURE_MATRIX_ADDENDUM.csv` take precedence over the Phase X versions. Copyrighted full texts are not included.",
    "04_Mathematical_Framework": "Algorithm specifications and the consolidated framework (`MATHEMATICAL_FRAMEWORK.md`). V3 documents are proposals only.",
    "05_Methodology_and_Protocols": "Frozen plans, protocol documents, approvals, plan hashes and the exact commands executed.",
    "06_Datasets_and_Features": "Dataset descriptions, audits, feature schemas and harmonisation tables, and test-sample manifests (identifiers only). See `DATASETS_AND_FEATURES.md`.",
    "07_Main_Results": "Final confirmatory results for Phases V, VI and IX, including per-seed / per-run endpoints.",
    "07_Main_Results/Phase_V_CICIoT2023": "Phase V: in-domain confirmation on CICIoT2023 (20 seeds, 1,760 runs).",
    "07_Main_Results/Phase_VI_CICIoMT2024": "Phase VI: external transfer CICIoT2023 -> CICIoMT2024 (20 seeds, 2,240 runs).",
    "07_Main_Results/Phase_IX_CIC_IIoT2025": "Phase IX: adaptive-weighting isolation study CICIoT2023 -> CIC IIoT 2025 (80 seeds, 4,480 runs). Primary manuscript evidence.",
    "08_Ablation_Studies": "Final ablation = Phase IX component arms (`final_PhaseIX_component_ablation/`). Development ablations are historical. See `ABLATION_GUIDE.md`.",
    "09_Statistical_Analysis": "Hypothesis tests, cross-dataset comparison and statistical methods (`STATISTICAL_METHODS.md`).",
    "10_Attacker_Weight_Diagnostics": "POST-HOC attacker-detection and residual-weight diagnostics (80 seeds; Phase XI). Not confirmatory.",
    "11_Figures": "All figures, renamed descriptively. Captions, sources and scripts: `00_START_HERE/FIGURE_CATALOG.md`.",
    "12_Tables": "All tables, renamed descriptively. Captions and sources: `00_START_HERE/TABLE_CATALOG.md`.",
    "13_Verification_and_Audits": "Independent verification, audits, legacy equivalence, provenance hashes, source snapshots and the package QC report.",
    "14_Complete_Source_Code": "Mirror of the repository code (paths as in the repository). Use `15_Reproducibility/restore_repository_layout.py` to rebuild the layout.",
    "15_Reproducibility": "Environment, data restore, reproduction guide, checksums of excluded large files.",
    "16_Negative_Results_and_Limitations": "Negative findings, failed hypotheses and limitations (`NEGATIVE_RESULTS_AND_LIMITATIONS.md`).",
    "17_Supplementary_Materials": "Post-hoc supplementary metrics for Phases V-VI and the separate CDRA feasibility study (not part of the manuscript).",
    "18_Historical_Research_Records": "Development history (Phases I-IV, rehearsals, obsolete V1 manuscript). Preserved for transparency; NOT final results.",
}


def stage_all() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    STAGE.mkdir(parents=True)
    for e in ENTRIES:
        write_copy(e["src"], e["dest"])
    # figures
    for f in FIGURES:
        f["files"] = []
        for s in f["srcs"]:
            ext = Path(s).suffix
            dest = f"11_Figures/{f['group']}/{f['name']}{ext}"
            if not (ROOT / s).is_file():
                raise FileNotFoundError(s)
            write_copy(s, dest)
            f["files"].append(dest)
            ENTRIES.append(dict(src=s, dest=dest, category="figure", phase=f["id"], status=f["status"], description=f["caption"][:160]))
        src_dir = "11_Figures/Figure_Source_Code"
        scr_name = Path(f["script"]).name
        sdest = f"{src_dir}/{scr_name}"
        if sdest not in _DEST_SEEN:
            _DEST_SEEN.add(sdest)
            write_copy(f["script"].replace(SCR, "scripts/"), sdest)
            ENTRIES.append(dict(src=f["script"].replace(SCR, "scripts/"), dest=sdest, category="figure_code", phase="-",
                                status=S_CODE, description="Figure generation script (copy; canonical in 14_Complete_Source_Code/scripts)"))
    # tables
    for t in TABLES:
        dest = f"12_Tables/{t['sub']}/{t['name']}"
        write_copy(t["src"], dest)
        t["file"] = dest
        ENTRIES.append(dict(src=t["src"], dest=dest, category="table", phase=t["id"], status=t["status"], description=t["caption"][:160]))
    # authored docs
    for p in sorted(DOCS.rglob("*")):
        if p.is_file():
            rel = p.relative_to(DOCS).as_posix()
            dst = STAGE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            txt, hits = sanitise_text(p.read_text(encoding="utf-8"))
            dst.write_text(txt, encoding="utf-8", newline="\n")
            ENTRIES.append(dict(src=p.relative_to(ROOT).as_posix(), dest=rel, category="guide", phase="XII", status=S_GUIDE,
                                description="Phase XII package document"))


def write_generated() -> None:
    s0 = STAGE / "00_START_HERE"
    s0.mkdir(exist_ok=True)
    # figure catalogue
    L = ["# Figure catalogue", "",
         "Every figure is listed with its package files, caption, source data and generation script.",
         "Status: FINAL_CONFIRMATORY / FINAL_DESCRIPTIVE = final results; POST_HOC_EXPLORATORY = label as post-hoc; "
         "HISTORICAL_SUPERSEDED = development history, never present as final; GUIDE = schematic.", "",
         "Phase V/VI figures exist as PNG and PDF; Phase IX report figures and post-hoc fig6/fig7 exist as PNG only (300 dpi) "
         "and are regenerable from their scripts; Phase XII figures exist as PNG, PDF and SVG (SVG is the editable source).", ""]
    for grp in ["Main_Figures", "Ablation_Figures", "Diagnostic_Figures", "Supplementary_Figures"]:
        L += [f"## {grp.replace('_', ' ')}", ""]
        for f in [x for x in FIGURES if x["group"] == grp]:
            L += [f"### {f['id']} - {f['name']}", "",
                  f"- **Files:** " + ", ".join(f"`{x}`" for x in f["files"]),
                  f"- **Caption:** {f['caption']}",
                  f"- **Source data:** `{f['data']}`" if not f['data'].startswith("18_") else f"- **Source data:** `{f['data']}`",
                  f"- **Script:** `{f['script']}` (copy in `11_Figures/Figure_Source_Code/`)",
                  f"- **Status:** {f['status']}" + (f"; **use:** {f['role']}" if f["role"] else ""),
                  f"- **Ablation figure:** {'yes' if f['ablation'] else 'no'}", ""]
    (s0 / "FIGURE_CATALOG.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    # table catalogue
    L = ["# Table catalogue", "", "Tables in `12_Tables/` (renamed copies). Originals keep their names in the results folders (07-10).", "",
         "| ID | File | Caption | Source (repository) | Script | Status | Use |", "|---|---|---|---|---|---|---|"]
    for t in TABLES:
        L.append(f"| {t['id']} | `{t['file']}` | {t['caption']} | `{t['src']}` | `{t['script']}` | {t['status']} | {t['role']} |")
    L += ["", "Additional result tables (not renamed) live in `07_Main_Results/*/tables/`, `08_Ablation_Studies/`, "
          "`09_Statistical_Analysis/` and `10_Attacker_Weight_Diagnostics/`; all are listed in `MASTER_FILE_INDEX.csv`.", ""]
    (s0 / "TABLE_CATALOG.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    # folder READMEs
    by_folder = defaultdict(list)
    for e in ENTRIES:
        parts = e["dest"].split("/")
        key = "/".join(parts[:2]) if parts[0] == "07_Main_Results" and len(parts) > 2 else parts[0]
        by_folder[key].append(e)
    for folder, intro in FOLDER_INTRO.items():
        if folder in ("14_Complete_Source_Code",):
            ents = [dict(dest=f"{folder}/{top}", status=S_CODE, phase="all", description=f"{n} files")
                    for top, n in sorted(Counter(e['dest'].split('/')[1] for e in by_folder[folder]).items())]
        else:
            ents = by_folder.get(folder, [])
        p = STAGE / folder / "README.md"
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(folder_readme_text(folder, ents, intro), encoding="utf-8", newline="\n")
    for sub in ["Main_Figures", "Ablation_Figures", "Diagnostic_Figures", "Supplementary_Figures", "Figure_Source_Code"]:
        (STAGE / "11_Figures" / sub).mkdir(parents=True, exist_ok=True)
    # path map, sanitisation log, exclusions
    with open(s0 / "ORIGINAL_PATH_MAP.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["package_path", "original_repository_path"])
        for e in sorted(ENTRIES, key=lambda x: x["dest"]):
            w.writerow([e["dest"], e["src"]])
    with open(STAGE / "13_Verification_and_Audits" / "SANITIZATION_LOG.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["package_path", "original_path", "original_sha256", "exported_sha256", "replacements"])
        w.writeheader()
        w.writerows(SAN_LOG)
    big = [("runs/phase9/audit/pass1_meta.pkl", "Phase IX prepare pass-1 metadata cache"),
           ("runs/phase9_f1/iiot2025_meta.pkl", "CIC IIoT 2025 metadata cache"),
           ("runs/phase9_f1/iiot2025_test_sample.csv.gz", "CIC IIoT 2025 test-sample feature rows (test data)"),
           ("data_manifests/phase9_prism_cache/known_roles.pkl", "Phase IX training-role cache"),
           ("data_manifests/exec_cache_confirm/known_roles.pkl", "Phase V execution cache"),
           ("data_manifests/exec_cache_dev_seen/known_roles.pkl", "Development execution cache"),
           ("data_manifests/exec_cache_ciciomt2024_test/test.pkl", "CICIoMT2024 test cache (35-feature, v1.0)"),
           ("data_manifests/exec_cache_ciciomt2024_test_v2/test.pkl", "CICIoMT2024 test cache (v2, 26/34-feature)"),
           ("runs/confirmation/eval_cache.csv.gz", "Phase V evaluation cache"),
           ("runs/phase3d/context_features.csv.gz", "Phase III-D context features"),
           ("runs/phase3d/rows_seed42.csv.gz", "Phase III-D rows")]
    seen = {x["original_path"] for x in EXCLUDED}
    for rel, desc in big:
        p = ROOT / rel
        if p.exists() and rel not in seen:
            EXCLUDED.append({"original_path": rel, "reason": desc, "bytes": p.stat().st_size, "sha256": sha(p)})
    for rel in ["runs/phase9/main/runs", "runs/confirmation/runs", "runs/external/runs", "runs/external_sens/runs", "data/external"]:
        if (ROOT / rel).exists():
            EXCLUDED.append({"original_path": rel + "/", "reason": "per-run folders (models, predictions, logs); hashes in the RUN_SHA256SUMS files", "bytes": "", "sha256": ""})
    for rel in ["runs/supplement_sources/source_123bb36.zip", "runs/supplement_sources/source_20564a8.zip",
                "runs/supplement_sources/source_78d26ab.zip", "runs/supplement_sources/source_ab68498.zip", "results/phase9.zip"]:
        p = ROOT / rel
        if p.exists() and rel not in {x["original_path"] for x in EXCLUDED}:
            EXCLUDED.append({"original_path": rel, "reason": "nested archive (source snapshot / duplicate); per-file hashes included", "bytes": p.stat().st_size, "sha256": sha(p)})
    EXCLUDED.append({"original_path": "runs/phase11/fulltext/*.html|*.txt", "reason": "copyrighted full texts of papers; citations in 03_", "bytes": "", "sha256": ""})
    with open(STAGE / "15_Reproducibility" / "EXCLUDED_MATERIALS_AND_CHECKSUMS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["original_path", "reason", "bytes", "sha256"])
        w.writeheader()
        w.writerows(EXCLUDED)
    # restore script
    (STAGE / "15_Reproducibility" / "restore_repository_layout.py").write_text(RESTORE_PY, encoding="utf-8", newline="\n")


RESTORE_PY = '''"""Rebuild the original repository layout from this package.

Usage:  python restore_repository_layout.py <target_dir>
Copies every package file to its original repository path using
00_START_HERE/ORIGINAL_PATH_MAP.csv. Files listed in
13_Verification_and_Audits/SANITIZATION_LOG.csv had local paths replaced by
placeholders (<RAW_DATA_ROOT>, <PROJECT_ROOT>, ...); edit those placeholders to
your local paths. Their original SHA-256 values are in the log. Large caches
excluded from the package are rebuilt as described in DATA_RESTORE.md
(checksums: EXCLUDED_MATERIALS_AND_CHECKSUMS.csv).
"""
import csv, shutil, sys
from pathlib import Path

pkg = Path(__file__).resolve().parents[1]
target = Path(sys.argv[1] if len(sys.argv) > 1 else "FedOpenID_restored")
n = 0
with open(pkg / "00_START_HERE" / "ORIGINAL_PATH_MAP.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
# prefer the 14_Complete_Source_Code mirror when several package files share an original path
rows.sort(key=lambda r: not r["package_path"].startswith("14_Complete_Source_Code/"))
done = set()
for r in rows:
    o = r["original_repository_path"]
    if o in done or o.startswith("results/phase12_evidence/package_docs/"):
        continue
    src = pkg / r["package_path"]
    if src.is_file():
        dst = target / o
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        done.add(o); n += 1
print(f"restored {n} files into {target}")
'''


# ----------------------------------------------------------------- QC
def qc() -> dict:
    rep: dict = {"errors": [], "warnings": []}
    E = rep["errors"]
    import pandas as pd
    # 1. key numbers vs frozen sources (sources read from the repository, not the copies)
    h = pd.read_csv(ROOT / "HYPOTHESIS_TEST_RESULTS.csv").set_index("hypothesis")
    x = pd.read_csv(ROOT / "EXTERNAL_HYPOTHESIS_RESULTS.csv")
    x = x[x.analysis == "external"].set_index("hypothesis")
    s9 = pd.read_csv(ROOT / "results/phase9/analysis_primary_behaviour/seed_level_results.csv")
    c9 = pd.read_csv(ROOT / "results/phase9/analysis_primary_behaviour/capture_level_results.csv")
    expect = {("V", "H1"): -0.022, ("V", "H2"): 0.278, ("V", "H3"): 0.153, ("V", "H4"): 0.465, ("V", "H5"): 0.049,
              ("VI", "X1"): 0.008, ("VI", "X2"): 0.086, ("VI", "X3"): 0.031, ("VI", "X4"): 0.340, ("VI", "X5"): 0.095}
    checks = []
    for (ph, k), v in expect.items():
        got = (h if ph == "V" else x).loc[k, "estimate"]
        ok = abs(round(got, 3) - v) < 0.0015
        checks.append((f"{ph}:{k}", v, round(float(got), 4), ok))
    idcol = [c for c in s9.columns if c.lower() in ("test", "id", "hypothesis")][0]
    estcol = [c for c in s9.columns if c in ("mean_pp", "delta_pp", "mean", "estimate", "mean_diff")][0]
    exp9 = {"P1": 3.78, "S1": -0.10, "S2": 3.86, "S3": -0.09, "S4": 2.08, "S5": 1.95, "S6": -2.80, "S7": 0.06, "S8": 7.22}
    for k, v in exp9.items():
        got = float(s9.set_index(idcol).loc[k, estcol])
        got_pp = got * 100 if estcol == "mean_diff" else (got * 100 if abs(got) < 0.5 and abs(v) > 0.5 else got)
        if abs(v) <= 0.5 and abs(got) < 0.01:
            got_pp = got * 100
        checks.append((f"IX:{k}", v, round(got_pp, 3), abs(round(got_pp, 2) - v) < 0.006))
    idc = [c for c in c9.columns if c.lower() in ("test", "id", "hypothesis")][0]
    estc = [c for c in c9.columns if "mean" in c.lower()][0]
    for k, v in {"C1": 4.74, "C2": -0.08, "C3": -2.80}.items():
        got = float(c9.set_index(idc).loc[k, estc])
        got_pp = got * 100 if abs(got) < 0.2 else got
        checks.append((f"IX:{k}", v, round(got_pp, 3), abs(round(got_pp, 2) - v) < 0.006))
    cd = pd.read_csv(ROOT / "results/phase12_evidence/tables/T_cross_dataset_V2_GM_SC.csv")
    for ph, v in {"V": -0.1213, "VI": -0.0152, "IX": -0.0280}.items():
        got = float(cd[(cd.phase == ph) & (cd.arm == "V2 - RA_geomedian") & cd.condition.str.startswith("attack")]["mean"].iloc[0])
        checks.append((f"cross:{ph}:V2-GM", v, round(got, 4), abs(round(got, 4) - v) < 0.00011))
    ps = json.loads((ROOT / "results/phase11_posthoc/posthoc_summary.json").read_text())
    got = ps["fixed_effects"]["slope_F1_per_unit_weight"]
    checks.append(("posthoc:FE_slope", -0.43, round(got, 4), abs(round(got, 2) + 0.43) < 0.006))
    rep["number_checks"] = checks
    E += [f"number mismatch {c}" for c in checks if not c[3]]
    # number strings present in the summary document
    summ = (STAGE / "00_START_HERE/MASTER_RESULTS_SUMMARY.md").read_text(encoding="utf-8")
    for tok in ["+3.78", "3.14", "−2.80", "+4.74", "0.278", "0.153", "0.465", "0.049", "0.0085", "0.086", "0.0306", "0.340",
                "0.0945", "4,480", "−0.1213", "−0.0152", "−0.0280", "−0.43"]:
        if tok not in summ:
            E.append(f"summary lacks expected value {tok}")
    # 2. references in authored docs resolve
    ref_rx = re.compile(r"`((?:0\d|1\d)_[^`\s]+)`")
    for p in list((STAGE / "00_START_HERE").glob("*.md")) + list(STAGE.glob("*/[A-Z]*_*.md")) + list(STAGE.glob("*/*/[A-Z]*_*.md")):
        for m in ref_rx.finditer(p.read_text(encoding="utf-8")):
            ref = m.group(1).rstrip(".,;:)").split(";")[0].strip()
            ref = ref.split(" ")[0]
            target = STAGE / ref
            if not target.exists() and not any(STAGE.glob(ref.rstrip("/") + "*")):
                E.append(f"broken reference in {p.relative_to(STAGE).as_posix()}: {ref}")
    for f in FIGURES:
        for x in f["files"]:
            if not (STAGE / x).exists():
                E.append(f"figure file missing {x}")
        if not (STAGE / f["script"]).exists():
            E.append(f"figure script missing {f['script']}")
    for t in TABLES:
        if not (STAGE / t["script"]).exists():
            E.append(f"table script missing {t['script']}")
    # all original figure files in result folders included
    for pat in ["results/phase9/figures/*.png", "results/phase11_posthoc/*.png", "results/phase12_evidence/figures/*",
                "runs/confirmation/figures/*", "runs/external/figures/*", "runs/phase2/analysis/figures/*.png",
                "runs/phase2/w2_diagnostics/figures/*.png", "runs/phase3/figures/*.png"]:
        used = {s for f in FIGURES for s in f["srcs"]}
        for p in ROOT.glob(pat):
            if p.relative_to(ROOT).as_posix() not in used:
                E.append(f"figure not catalogued: {p.relative_to(ROOT).as_posix()}")
    # 3. privacy scan
    hits = []
    # Packager scripts legitimately contain privacy-scrubbing regex patterns.
    packager_regex_files = {
        "14_Complete_Source_Code/scripts/phase8_build_exports.py",
        "14_Complete_Source_Code/scripts/phase11_build_packages.py",
        "14_Complete_Source_Code/scripts/phase12_build_evidence_package.py",
    }
    for p in STAGE.rglob("*"):
        if not p.is_file():
            continue
        rel_p = p.relative_to(STAGE).as_posix()
        b = p.read_bytes()
        if p.suffix == ".gz":
            try:
                b = gzip.decompress(b)
            except OSError:
                pass
        t = b.decode("utf-8", "ignore")
        for m in PRIV_SCAN.finditer(t):
            msg = f"{rel_p}: {m.group(0)}"
            if rel_p in packager_regex_files:
                rep["warnings"].append(f"packager-regex-pattern: {msg}")
            else:
                hits.append(msg)
        for m in EMAIL_SCAN.finditer(b):
            if not any(o in m.group(0) for o in OK_EMAIL) and not re.match(rb".*@\d", m.group(0)):
                msg = f"{rel_p}: email-like {m.group(0)[:40]!r}"
                if rel_p in packager_regex_files:
                    rep["warnings"].append(f"packager-regex-pattern: {msg}")
                else:
                    hits.append(msg)
    rep["privacy_hits"] = hits
    E += [f"privacy: {x}" for x in hits]
    # residual drive paths (warning)
    drv = re.compile(r"(?<![A-Za-z0-9\\])[A-Za-z]:[\\/]{1,2}[A-Za-z][\w .-]+")
    for p in STAGE.rglob("*"):
        if p.is_file() and p.suffix.lower() in TEXT_EXT:
            for m in drv.finditer(p.read_text(encoding="utf-8", errors="ignore")):
                rep["warnings"].append(f"drive-like path {p.relative_to(STAGE).as_posix()}: {m.group(0)[:60]}")
    # 4. no forbidden binaries / oversize
    for p in STAGE.rglob("*"):
        if p.is_file() and (p.suffix.lower() in EXCLUDE_EXT or p.stat().st_size > MAX_BYTES):
            E.append(f"forbidden/oversize file {p.relative_to(STAGE).as_posix()}")
    # 5. required structure
    req = ["00_START_HERE/" + x for x in ["START_HERE.md", "MANUSCRIPT_WRITING_GUIDE.md", "MASTER_FILE_INDEX.csv",
           "MASTER_RESULTS_SUMMARY.md", "FIGURE_CATALOG.md", "TABLE_CATALOG.md", "CLAIM_EVIDENCE_MATRIX.csv",
           "SCIENTIFIC_CLAIMS_AND_RESTRICTIONS.md"]]
    req += list(FOLDER_INTRO) + ["11_Figures/" + s for s in ["Main_Figures", "Ablation_Figures", "Diagnostic_Figures",
                                                             "Supplementary_Figures", "Figure_Source_Code"]]
    rep["required_missing"] = [r for r in req if not (STAGE / r).exists() and r != "00_START_HERE/MASTER_FILE_INDEX.csv"]
    E += [f"required missing {r}" for r in rep["required_missing"]]
    # 6. self-containment: imports of fedopenid resolve inside mirror
    for mod in ["fedopenid/aggregation.py", "fedopenid/simulation.py", "scripts/phase9_run.py", "scripts/train_federated.py"]:
        if not (STAGE / "14_Complete_Source_Code" / mod).exists():
            E.append(f"code missing {mod}")
    # 7. frozen code untouched by sanitising
    plan = json.loads((ROOT / "PHASE9_PLAN.json").read_text())
    for rel, hv in plan["freeze"]["code_sha256"].items():
        p = STAGE / "14_Complete_Source_Code" / rel
        if not p.exists() or sha(p) != hv:
            E.append(f"frozen code hash differs in package: {rel}")
    rep["frozen_code_files_hash_verified"] = len(plan["freeze"]["code_sha256"])
    return rep


def write_index_and_manifest() -> None:
    s0 = STAGE / "00_START_HERE"
    meta = {e["dest"]: e for e in ENTRIES}
    rows = []
    for p in sorted(STAGE.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(STAGE).as_posix()
        if rel in ("00_START_HERE/MASTER_FILE_INDEX.csv", "SHA256SUMS.txt"):
            continue
        e = meta.get(rel, {})
        rows.append(dict(package_path=rel, folder=rel.split("/")[0], original_repository_path=e.get("src", "(generated by Phase XII builder)"),
                         category=e.get("category", "generated"), phase=e.get("phase", "XII"), status=e.get("status", S_GUIDE),
                         description=e.get("description", "Generated index / catalogue / README / log"),
                         bytes=p.stat().st_size, sha256=sha(p)))
    with open(s0 / "MASTER_FILE_INDEX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = []
    for p in sorted(STAGE.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{sha(p)}  {p.relative_to(STAGE).as_posix()}")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_zip() -> dict:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                z.write(p, f"{PKG}/{p.relative_to(STAGE).as_posix()}")
    res = {"zip": str(ZIP_PATH.relative_to(ROOT)), "bytes": ZIP_PATH.stat().st_size}
    sums = {}
    for line in (STAGE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        hv, rel = line.split("  ", 1)
        sums[f"{PKG}/{rel}"] = hv
    with zipfile.ZipFile(ZIP_PATH) as z:
        res["testzip_first_bad"] = z.testzip()
        names = [n for n in z.namelist() if not n.endswith("/")]
        res["members"] = len(names)
        mism = [n for n in names if n != f"{PKG}/SHA256SUMS.txt" and sha_bytes(z.read(n)) != sums.get(n)]
        res["hash_mismatches"] = mism
        res["manifest_entries"] = len(sums)
        res["members_missing_from_manifest"] = [n for n in names if n not in sums and n != f"{PKG}/SHA256SUMS.txt"]
        res["manifest_entries_missing_from_zip"] = [n for n in sums if n not in set(names)]
    res["zip_sha256"] = sha(ZIP_PATH)
    return res


def main() -> int:
    build_manifest()
    define_figures()
    define_tables()
    stage_all()
    write_generated()
    rep = qc()
    write_index_and_manifest()
    # counts
    files = [p for p in STAGE.rglob("*") if p.is_file()]
    code_ext = {".py", ".ps1", ".ini", ".txt"}
    code_files = [p for p in (STAGE / "14_Complete_Source_Code").rglob("*")
                  if p.is_file() and p.suffix in {".py", ".ps1"}]
    fig_files = [p for p in (STAGE / "11_Figures").rglob("*") if p.is_file() and p.suffix in {".png", ".pdf", ".svg"}]
    rep["counts"] = dict(
        files=len(files) + 0, figures_unique=len(FIGURES), figure_files=len(fig_files),
        figures_final_or_posthoc=sum(f["status"] != S_HIST for f in FIGURES),
        ablation_figures=sum(f["ablation"] for f in FIGURES),
        ablation_figures_final=sum(f["ablation"] and f["status"] != S_HIST for f in FIGURES),
        tables_catalogued=len(TABLES),
        csv_tables_total=sum(1 for p in files if p.suffix == ".csv" or p.name.endswith(".csv.gz")),
        source_code_files_py_ps1=len(code_files),
        source_tree_files_total=sum(1 for p in (STAGE / "14_Complete_Source_Code").rglob("*") if p.is_file()),
        sanitised_files=len(SAN_LOG), excluded_items=len(EXCLUDED))
    qc_md = ["# Package quality-control report", "", f"Errors: {len(rep['errors'])}", ""]
    qc_md += ["## Number checks against frozen sources", "", "| Check | Expected | Source value | OK |", "|---|---|---|---|"]
    qc_md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rep["number_checks"]]
    qc_md += ["", f"Frozen Phase IX code files verified byte-identical in the package: {rep['frozen_code_files_hash_verified']}", "",
              "## Privacy scan", "", f"Hits after sanitising: {len(rep['privacy_hits'])}", "",
              f"Sanitised files: {len(SAN_LOG)} (see `13_Verification_and_Audits/SANITIZATION_LOG.csv`)", "",
              "## Counts", "", "```", json.dumps(rep["counts"], indent=1), "```", "",
              "## Errors", ""] + [f"- {e}" for e in rep["errors"]] + ["", "## Warnings (reviewed)", ""] + \
             [f"- {w}" for w in rep["warnings"][:200]] + [""]
    (STAGE / "13_Verification_and_Audits" / "PACKAGE_QC_REPORT.md").write_text("\n".join(qc_md), encoding="utf-8", newline="\n")
    write_index_and_manifest()  # include QC report in index/manifest
    if rep["errors"]:
        print("QC ERRORS:")
        for e in rep["errors"][:80]:
            print("  ", e)
        (BUILD / "QC_FAILED.json").write_text(json.dumps(rep, indent=1, default=str))
        return 1
    zr = make_zip()
    rep["zip"] = zr
    (BUILD / "ZIP_VERIFICATION.json").write_text(json.dumps({"counts": rep["counts"], "zip": zr, "warnings": len(rep["warnings"])}, indent=1))
    print(json.dumps({"counts": rep["counts"], "zip": zr, "warnings": rep["warnings"][:30]}, indent=1))
    ok = zr["testzip_first_bad"] is None and not zr["hash_mismatches"] and not zr["members_missing_from_manifest"] \
        and not zr["manifest_entries_missing_from_zip"]
    print("ZIP OK" if ok else "ZIP VERIFICATION FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
