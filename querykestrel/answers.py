"""Conservative canonical answer extraction, shared across agent stages."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Candidate:
    answer: str
    status: str
    modified: bool
    action: str


def normalize_candidate(raw, question=""):
    if not isinstance(raw, str):
        raw = ""
    result = raw.strip()
    actions = []
    if result != raw:
        actions.append("trimmed")
    json_requested = bool(
        re.search(
            r"\b(?:return|output|respond|answer|format|give)\b[^.!?\n]{0,70}\bjson\b|\bjson\b[^.!?\n]{0,40}\b(?:format|object|output)\b",
            str(question),
            re.I,
        )
    )
    fence = re.fullmatch(r"```(?:text|json)?\s*\n([\s\S]*?)\n```", result, re.I)
    if fence and not json_requested:
        result = fence.group(1).strip()
        actions.append("removed_fence")
    malformed_internal = False
    if not json_requested and result.startswith("{"):
        try:
            value = json.loads(result, parse_float=Decimal, parse_int=Decimal)
        except (ValueError, TypeError):
            value = None
            malformed_internal = bool(re.match(r'^\{\s*"answer"\s*:', result))
        if (
            isinstance(value, dict)
            and "answer" in value
            and set(value) <= {"answer", "status", "confidence", "metadata", "explanation"}
            and isinstance(value["answer"], (str, Decimal))
        ):
            result = str(value["answer"]).strip()
            actions.append("unwrapped_answer_envelope")
    status = "answer"
    if not result:
        status = "empty"
    elif malformed_internal:
        status = "invalid_internal"
    elif re.search(
        r'dsml|<\s*/?\s*(?:tool_calls?|function_calls?|invoke)\b|<\|(?:tool_call|function_call)|^\s*\{\s*"(?:tool_calls|function_call)"\s*:',
        result,
        re.I,
    ):
        status = "invalid_protocol"
    elif re.match(
        r"^\s*(?:(?:i\s+)?(?:cannot|can\s+not|can't|am unable to|unable to)\s+(?:determine|answer|find|identify|provide|verify)|(?:there is\s+)?(?:not enough|insufficient)\s+(?:information|evidence))\b",
        result.replace("’", "'"),
        re.I,
    ):
        status = "abstention"
    return Candidate(result, status, result != raw, ",".join(actions) if actions else "unchanged")
