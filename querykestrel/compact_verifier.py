"""Compact verifier protocol translated to the existing conservative assessor."""

from querykestrel.evidence_verification import assess_verdict

SCHEMA = 'JSON only: {"verdict":"SUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE|AMBIGUOUS|FORMAT_ERROR","complete":true,"format_ok":true,"support":["E1"],"contradictions":[],"missing":[],"repair":""}. Cite existing evidence IDs. Do not mark SUPPORTED if uncertain.'


def assess_compact(raw, evidence):
    if not isinstance(raw, dict):
        return assess_verdict(None, evidence)
    if type(raw.get("complete")) is not bool or type(raw.get("format_ok")) is not bool:
        return assess_verdict(None, evidence)
    missing = raw.get("missing")
    support = raw.get("support")
    contradictions = raw.get("contradictions")
    repair = raw.get("repair")
    if not all(
        isinstance(x, list) and all(isinstance(y, str) and y.strip() for y in x)
        for x in (missing, support, contradictions)
    ) or not isinstance(repair, str):
        return assess_verdict(None, evidence)
    missing = missing + ([] if raw["complete"] else ["Candidate incomplete"])
    normalized = {
        "verdict": raw.get("verdict"),
        "claims": [],
        "supporting_evidence_ids": support,
        "contradicting_evidence_ids": contradictions,
        "missing_requirements": missing,
        "calculation_errors": [],
        "format_errors": [] if raw["format_ok"] else ["Answer format mismatch"],
        "recommended_next_action": repair,
    }
    return assess_verdict(normalized, evidence)
