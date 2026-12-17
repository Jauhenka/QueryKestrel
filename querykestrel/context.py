"""Compact only retrievable research evidence, leaving task constraints intact."""

import json


def bound_research_context(messages, research_call_ids, max_chars):
    result = [dict(m) for m in messages]
    positions = [
        i
        for i, m in enumerate(result)
        if m.get("role") == "tool" and m.get("tool_call_id") in research_call_ids
    ]
    total = sum(len(str(result[i].get("content") or "")) for i in positions)
    for i in positions:
        if total <= max_chars:
            break
        content = result[i].get("content") or ""
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and data.get("evidence_id"):
            replacement = json.dumps(
                {
                    "status": "ok",
                    "evidence_id": data["evidence_id"],
                    "note": "Use research_inspect to retrieve original source evidence.",
                }
            )
            result[i]["content"] = replacement
            total -= len(content) - len(replacement)
    return result


def serialize_research_result(value, limit=9500):
    """Keep JSON valid and announce truncation while retaining evidence IDs."""
    data = json.loads(json.dumps(value, ensure_ascii=False))

    def encode():
        return json.dumps(data, ensure_ascii=False)

    text = encode()
    if not isinstance(data, dict):
        return (
            text
            if len(text) <= limit
            else json.dumps({"status": "error", "category": "OUTPUT_TOO_LARGE", "truncated": True})
        )
    lists = []
    for key in ("results", "links", "elements", "headings", "tables", "rows"):
        if isinstance(data.get(key), list):
            lists.append(data[key])
    if isinstance(data.get("table"), dict) and isinstance(data["table"].get("rows"), list):
        lists.insert(0, data["table"]["rows"])
    for items in lists:
        while items and len(text) > limit:
            items.pop()
            data["truncated"] = True
            text = encode()
    if len(text) > limit and isinstance(data.get("excerpt"), str):
        data["excerpt"] = data["excerpt"][:1000]
        data["truncated"] = True
        text = encode()
    if len(text) > limit:
        data = {
            "status": "error",
            "category": "OUTPUT_TOO_LARGE",
            "truncated": True,
            "evidence_id": data.get("evidence_id"),
            "note": "Use targeted inspection or smaller ranges.",
        }
        text = encode()
    return text
