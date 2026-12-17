"""Coarse failure categories; never retain exception messages or source content."""

import json
import re

ERROR_CATEGORIES = frozenset(
    {
        "TIMEOUT",
        "DEADLINE_EXCEEDED",
        "TOOL_BUDGET_EXHAUSTED",
        "INVALID_ARGUMENT",
        "CONNECTION_ERROR",
        "HTTP_4XX",
        "HTTP_5XX",
        "HTTP_ERROR",
        "SEARCH_UNAVAILABLE_OR_NO_RESULTS",
        "PAGE_UNAVAILABLE",
        "NO_MATCHES",
        "ATTACHMENT_UNAVAILABLE",
        "PROVIDER_UNAVAILABLE",
        "PROVIDER_NOT_CONFIGURED",
        "TOOL_ERROR",
        "UNKNOWN",
    }
)


def exception_category(exc):
    if isinstance(exc, TimeoutError):
        return "TIMEOUT"
    # Provider libraries expose timeouts and network failures under these stable names.
    name = type(exc).__name__
    if name in {"APITimeoutError", "ReadTimeout", "ConnectTimeout", "Timeout"}:
        return "TIMEOUT"
    if name in {"APIConnectionError", "ConnectionError", "ConnectError"}:
        return "CONNECTION_ERROR"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "INVALID_ARGUMENT"
    try:
        status = getattr(exc, "status_code", None)
    except Exception:
        status = None
    if type(status) is int and 400 <= status <= 499:
        return "HTTP_4XX"
    if type(status) is int and 500 <= status <= 599:
        return "HTTP_5XX"
    return "UNKNOWN"


def tool_failure_category(tool, result):
    text = result.lower()
    if text.startswith("web search unavailable"):
        return "SEARCH_UNAVAILABLE_OR_NO_RESULTS"
    match = re.match(r"^page retrieval unavailable: http ([1-5][0-9]{2})\.", text)
    if match:
        status = int(match.group(1))
        return "HTTP_4XX" if 400 <= status < 500 else "HTTP_5XX" if status >= 500 else "HTTP_ERROR"
    if text.startswith(("page search returned no matches", "pdf search returned no matches")):
        return "NO_MATCHES"
    if text.startswith(
        ("page retrieval unavailable", "pdf search unavailable", "unsupported url", "too many redirects")
    ):
        return "PAGE_UNAVAILABLE"
    if text.startswith(("attachment unavailable", "no attachment provided")):
        return "ATTACHMENT_UNAVAILABLE"
    if text.startswith(("vision model is not configured", "transcription model is not configured")):
        return "PROVIDER_NOT_CONFIGURED"
    if text.startswith(("vision unavailable", "transcription unavailable")):
        return "PROVIDER_UNAVAILABLE"
    if tool == "recognize_chessboard":
        try:
            reason = json.loads(result).get("reason")
            if reason == "TIMEOUT":
                return "TIMEOUT"
            if reason == "DISABLED":
                return "PROVIDER_NOT_CONFIGURED"
            if reason == "UNAVAILABLE":
                return "PROVIDER_UNAVAILABLE"
        except (ValueError, TypeError, AttributeError):
            pass
    if tool == "transcribe_audio_segment":
        try:
            if json.loads(result).get("error") == "Audio segment budget exhausted.":
                return "TOOL_BUDGET_EXHAUSTED"
        except (ValueError, TypeError, AttributeError):
            pass
    if text.startswith(("tool failed:", "error:")):
        return "TOOL_ERROR"
    return "UNKNOWN"
