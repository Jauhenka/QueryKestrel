"""Privacy-safe structural diagnostics for provider output."""

import json
import re

from querykestrel.protocol import recover_tool_calls


def describe_response(msg, finish_reason, output_tokens, output_limit, schemas=None):
    content = getattr(msg, "content", None) or ""
    calls = getattr(msg, "tool_calls", None) or []
    marker = bool(re.search(r'<[^>]*(?:DSML|tool_call|function_call)|"tool_calls"\s*:', content, re.I))
    incomplete_json = False
    if content.lstrip().startswith("{"):
        try:
            json.loads(content)
        except ValueError:
            incomplete_json = True
    incomplete_args = False
    for c in calls:
        try:
            json.loads(c.function.arguments)
        except (ValueError, TypeError, AttributeError):
            incomplete_args = True
    if finish_reason == "length":
        category = "truncated_tool_arguments" if calls else "truncated_content"
    elif calls:
        category = "malformed_tool_call" if incomplete_args else "native_tool_call"
    elif marker:
        category = (
            "recoverable_serialized_tool_call"
            if schemas and recover_tool_calls(content, schemas, finish_reason)
            else "malformed_tool_call"
        )
    elif not content.strip():
        category = "empty_response"
    else:
        category = "complete_final_answer"
    return {
        "category": category,
        "finish_reason": finish_reason,
        "output_tokens": output_tokens,
        "output_token_limit": output_limit,
        "native_tool_calls": bool(calls),
        "native_tool_call_count": len(calls),
        "argument_parse_status": "invalid"
        if incomplete_args
        else "valid"
        if calls
        else "not_applicable",
        "apparent_serialized_tool_call": marker,
        "incomplete_json": incomplete_json,
        "incomplete_tool_arguments": incomplete_args,
    }
