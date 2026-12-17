"""Validate model verdict structure without treating model claims as facts."""

VERDICTS = {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS", "FORMAT_ERROR"}
LIST_FIELDS = (
    "claims",
    "supporting_evidence_ids",
    "contradicting_evidence_ids",
    "missing_requirements",
    "calculation_errors",
    "format_errors",
)


def video_support_is_metadata_only(question, support_ids, evidence):
    """Detect citations that do not provide scene-level evidence for video counts."""
    import re

    if (
        not isinstance(question, str)
        or not re.search(r"\bvideo\b", question, re.I)
        or not re.search(
            r"\b(?:simultaneously|simultaneous|on camera|on screen|at the same time)\b", question, re.I
        )
    ):
        return False
    by_id = {item.get("id"): item for item in evidence if isinstance(item, dict)}
    cited = [by_id[x] for x in support_ids if x in by_id]
    if not cited:
        return False

    def metadata_only(item):
        if not item.get("ok"):
            return True
        text = str(item.get("excerpt", "")).casefold()
        if item.get("tool") in ("web_search", "inspect_video_frames", "detect_birds_in_video"):
            return True
        if re.search(r"youtube\.com/oembed\b", text) and (
            '"type":"video"' in text or '"type": "video"' in text
        ):
            return True
        return not bool(
            re.search(
                r"\b(?:simultaneously|at the same time|together|same (?:shot|frame|scene))\b", text
            )
        )

    return all(metadata_only(item) for item in cited)


def assess_verdict(raw, evidence):
    """Return a conservative verdict and machine-readable consistency findings."""
    if not isinstance(raw, dict):
        return {"verdict": "AMBIGUOUS", "supported": None, "consistency_errors": ["invalid_schema"]}
    result = dict(raw)
    errors = []
    if raw.get("verdict") not in VERDICTS:
        errors.append("invalid_verdict")
    for key in LIST_FIELDS:
        if not isinstance(raw.get(key), list) or not all(
            isinstance(x, str) and x.strip() for x in raw.get(key, [])
        ):
            errors.append("invalid_" + key)
    if not isinstance(raw.get("recommended_next_action"), str):
        errors.append("invalid_recommended_next_action")
    if errors:
        result.update(verdict="AMBIGUOUS", supported=None, consistency_errors=errors)
        return result
    by_id = {e.get("id"): e for e in evidence if e.get("id")}
    support = raw["supporting_evidence_ids"]
    contradiction = raw["contradicting_evidence_ids"]
    if any(x not in by_id for x in support + contradiction):
        errors.append("unknown_evidence_id")
    if any(x in by_id and not by_id[x].get("ok") for x in support):
        errors.append("failed_supporting_evidence")
    if any(x in by_id and not by_id[x].get("ok") for x in contradiction):
        errors.append("failed_contradicting_evidence")
    if raw["verdict"] == "SUPPORTED":
        if any(
            raw[k]
            for k in (
                "contradicting_evidence_ids",
                "missing_requirements",
                "calculation_errors",
                "format_errors",
            )
        ):
            errors.append("supported_with_unresolved_findings")
        if not support:
            errors.append("missing_supporting_evidence")
    if (
        raw["verdict"] == "CONTRADICTED"
        and not contradiction
        and not raw["calculation_errors"]
        and not raw["format_errors"]
    ):
        errors.append("contradiction_without_evidence")
    if errors:
        result["verdict"] = "AMBIGUOUS"
    result["supported"] = (
        True
        if result["verdict"] == "SUPPORTED"
        else False
        if result["verdict"] in ("CONTRADICTED", "FORMAT_ERROR")
        else None
    )
    result["consistency_errors"] = errors
    return result
