"""Phase XI: apply wording corrections to the Phase X research documents.

Exact string replacements only; each must match exactly once, or the script aborts
without writing. Corrections are logged in PHASE11_CLAIM_CORRECTIONS.md.
"""
import pathlib, sys

R = pathlib.Path(__file__).resolve().parents[1]
EDITS = {
    "PHASE10_FINAL_RECOMMENDATION.md": [
        ("- its own pre-registration on fresh data.", "- its own pre-specified, hash-frozen plan on fresh data."),
        ("HRA (2025) is near-identical (`PHASE10_LITERATURE_REVIEW.md` §3).",
         "HRA (2025) is the closest published design: it shares the GM reference and an EMA trust state, but scores by L2 distance with a hard zero cutoff and has no floors (full-text check, `PHASE11_FULLTEXT_LITERATURE_REVIEW.md` §2)."),
        ("   - detection is perfect (AUROC 1.0);",
         "   - for the tested sign/scale attacks with fewer than half the clients attacking, GM-referenced detection was perfect (AUROC 1.0);"),
        ("4. **The absolute ceiling comes from domain shift** (clean F1 ≈ 0.46 for every arm) [V]. No aggregation rule can raise it.",
         "4. **The low clean level is consistent with domain shift** (clean F1 ≈ 0.46 for every arm) [V]. The tested arms did not change it; whether another aggregation or training method could is untested, and domain shift is not proven to be the sole cause."),
        ('"Detection is not exclusion: a pre-registered evaluation', '"Detection is not exclusion: a pre-specified, hash-frozen evaluation'),
        ("  1. A pre-registered, capture-level, leakage-audited protocol.",
         "  1. A pre-specified, hash-frozen, capture-level, leakage-audited protocol (not publicly preregistered)."),
    ],
    "PHASE10_PROPOSED_EXPERIMENTAL_PROTOCOL.md": [
        ("frozen and hashed in a new pre-registration (`PHASE11_PLAN.json`)",
         "frozen and hashed in a new pre-specified plan (`PHASE11_PLAN.json`; public preregistration optional)"),
    ],
    "PHASE10_Q1_PUBLICATION_ASSESSMENT.md": [
        ("HRA [L44] is near-identical.", "HRA [L44] is the closest published design (GM reference plus EMA reputation), although it differs in scoring and allows zero weight."),
        ("- Pre-registered, hash-frozen protocol", "- Pre-specified, hash-frozen protocol (not publicly preregistered)"),
        ("- Diagnostic insight: perfect detection with incomplete exclusion;",
         "- Diagnostic insight: perfect detection under the tested sign/scale attacks with incomplete exclusion;"),
        ("- Honest reporting of the domain-shift ceiling, consistent with independent work [L53].",
         "- Honest reporting of the low clean level, consistent with domain shift and with independent work [L53] (an association, not a proven cause)."),
    ],
    "PHASE10_RESEARCH_GAP_ANALYSIS.md": [
        ("| No (HRA is near-identical) |", "| No (HRA is the closest; see Phase XI) |"),
        ("  - pre-registered frozen plans with hashes;", "  - pre-specified, hash-frozen plans (not publicly preregistered);"),
        ("Optional, as an exploratory study pre-registered separately", "Optional, as an exploratory study pre-specified separately"),
    ],
    "PHASE10_V2_FAILURE_ANALYSIS.md": [
        ("Sign flipping with bounded norm is perfectly separable by direction (AUROC 1.0).",
         "For the tested sign/scale attacks with fewer than half the clients attacking, the attackers were perfectly separable by direction from the GM reference (AUROC 1.0). This does not extend to untested attacks."),
        ("| Explains the *absolute ceiling*: a gap of ≈ 0.10 between clean and the best attacked arm, against a clean level of only 0.46 |",
         "| Consistent with the low *absolute level* (association; not a proven cause): a gap of ≈ 0.10 between clean and the best attacked arm, against a clean level of only 0.46 |"),
        ("The low absolute performance comes mainly from cross-testbed domain shift and representation (verified by clean-run failure), which no aggregation rule can fix. A new aggregation rule can at best close the ≈ 10 pp gap between the attacked and clean runs. It cannot raise the clean ceiling.",
         "The low absolute performance is consistent with cross-testbed domain shift and representation limits: clean runs are equally low for every tested arm. This is an observed association, not an established cause, and only the tested aggregators were compared on clean data. Among the tested arms, aggregation changed the attacked-versus-clean gap (≈ 10 pp) but not the clean level."),
    ],
    "PHASE10_V3_CANDIDATE_COMPARISON.md": [
        ("- **Advantages.** It addresses the 0.46 clean ceiling, which aggregation cannot.",
         "- **Advantages.** It targets the 0.46 clean level, which none of the tested aggregation rules changed."),
        ("- **Content.** The Phase IX pre-registered, capture-level,", "- **Content.** The Phase IX pre-specified, hash-frozen, capture-level,"),
        ("  - the clean ceiling is set by domain shift.", "  - the clean level is low for every arm, consistent with (not proven to be caused by) domain shift."),
        ("would need new data under a new pre-registration.", "would need new data under a new pre-specified, hash-frozen plan."),
    ],
}


def main():
    staged = {}
    for name, edits in EDITS.items():
        p = R / name
        t = p.read_text(encoding="utf-8")
        for old, new in edits:
            n = t.count(old)
            if n != 1:
                sys.exit(f"ABORT: {name}: expected 1 match, found {n}: {old[:70]!r}")
            t = t.replace(old, new)
        staged[p] = t
    for p, t in staged.items():
        p.write_text(t, encoding="utf-8", newline="\n")
    print(f"applied {sum(len(e) for e in EDITS.values())} edits to {len(staged)} files")


if __name__ == "__main__":
    main()
