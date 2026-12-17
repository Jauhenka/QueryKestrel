"""Conservative metadata about verification; no semantic claim of correctness."""


def classify_verification(verdict, execution_status):
    statuses = {
        "no_candidate": "NO_CANDIDATE",
        "timeout": "DEADLINE_OR_PROVIDER_TIMEOUT",
        "truncated": "TRUNCATED_RESPONSE",
        "provider_failure": "PROVIDER_FAILURE",
        "budget_exhausted": "VERIFICATION_BUDGET_EXHAUSTED",
        "not_executed": "NOT_EXECUTED",
    }
    if execution_status in statuses:
        return statuses[execution_status]
    if not isinstance(verdict, dict) or verdict.get("consistency_errors"):
        return "INVALID_STRUCTURED_RESPONSE"
    return verdict.get("verdict", "UNKNOWN")


def diagnostic_summary(verdict):
    if not isinstance(verdict, dict):
        verdict = {}
    findings = verdict.get("deterministic_findings") or []
    return {
        "verifier_verdict": verdict.get("verdict", "UNKNOWN"),
        "intermediate_claims_present": bool(verdict.get("claims")),
        "complete_answer_support": "unknown",
        "all_requirements_satisfied": "unknown",
        "temporal_scope": "unknown",
        "format_errors": bool(verdict.get("format_errors"))
        or any(
            isinstance(x, dict) and x.get("validator") == "format" and x.get("status") == "mismatch"
            for x in findings
        ),
        "calculation_errors": bool(verdict.get("calculation_errors")),
        "missing_requirements": bool(verdict.get("missing_requirements")),
        "contradictory_evidence": bool(verdict.get("contradicting_evidence_ids")),
        "schema_errors": bool(verdict.get("consistency_errors")),
    }
