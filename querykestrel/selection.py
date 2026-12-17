"""Evidence-limited candidate comparison; no benchmark-specific logic."""

import re
from decimal import Decimal, InvalidOperation


def equivalent(a, b):
    x = str(a or "").strip()
    y = str(b or "").strip()
    pat = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    if re.fullmatch(pat, x) and re.fullmatch(pat, y):
        try:
            return Decimal(x.replace(",", "")) == Decimal(y.replace(",", ""))
        except InvalidOperation:
            pass
    return " ".join(x.casefold().split()) == " ".join(y.casefold().split())


def eligible_support(ids, evidence):
    available = {x.get("id") for x in evidence if x.get("ok") and x.get("id")}
    return bool(ids) and all(x in available for x in ids)


def second_pass_reason(record):
    answer = str(record.get("final_answer") or "").strip()
    cat = (record.get("verification_diagnostics") or {}).get("category", "")
    if not answer:
        return "no_complete_candidate"
    if cat in (
        "TRUNCATED_RESPONSE",
        "INVALID_STRUCTURED_RESPONSE",
        "PROVIDER_FAILURE",
        "VERIFICATION_BUDGET_EXHAUSTED",
    ):
        return None
    if cat in ("CONTRADICTED", "FORMAT_ERROR", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS"):
        return "unresolved_" + cat.lower()
    if record.get("termination_reason") in ("exception", "technical_failure"):
        return "recoverable_execution_failure"
    return None


def conservative_choice(first, second):
    if not first.get("answer"):
        return "second" if second.get("answer") else "reject_both"
    if not second.get("answer"):
        return "first"
    if equivalent(first["answer"], second["answer"]):
        return "first"
    bad = {"CONTRADICTED", "FORMAT_ERROR"}
    if first.get("status") in bad and second.get("status") in bad:
        return "reject_both"
    if first.get("status") in bad and second.get("status") not in bad:
        return "second"
    if second.get("status") in bad and first.get("status") not in bad:
        return "first"
    return "uncertain"


def simple_fast_path(question, filename):
    if filename:
        return False
    return bool(
        re.fullmatch(
            r"\s*(?:what is|calculate|compute)\s+[0-9]+(?:\s*[+\-*/]\s*[0-9]+){1,3}\s*\??\s*",
            str(question),
            re.I,
        )
    )
