"""Conservative typed answer representations derived from explicit task wording."""

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, TypedDict


class AnswerRepresentation(TypedDict):
    answer_type: str
    semantic_value: Any
    raw_semantic_answer: str
    source_unit: str | None
    requested_unit: str | None
    numeric_scale: str | None
    precision: int | None
    requested_scope: str | None
    item_count: int | None
    ordering: str | None
    delimiter: str | None
    exclusions: list
    evidence_refs: list
    render_policy: str
    rendered_answer: str


_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def derive_contract(question):
    q = str(question)
    l = q.lower()
    has_explanation = bool(re.search(r"\b(?:explain|show (?:your |the )?work|justify|reasoning)\b", l))
    only_number = bool(
        re.search(
            r"\b(?:return|give|provide|answer)\s+(?:only\s+)?(?:the\s+|a\s+)?(?:number|integer|decimal|numeric value)\b",
            l,
        )
    ) or bool(re.search(r"\b(?:number|integer|numeric value)\s+only\b", l))
    omit_units = bool(re.search(r"\b(?:without|omit|do not (?:include|add))\s+(?:the\s+)?units?\b", l))
    precision = None
    m = re.search(r"\b(?:to|with)\s+(\d+|one|two|three|four|five|six)\s+decimal places?\b", l)
    if m:
        precision = int(m.group(1)) if m.group(1).isdigit() else _WORDS[m.group(1)]
    if precision is not None and precision > 6:
        precision = None
    scale = (
        "thousand"
        if re.search(r"\bin thousands\b", l)
        else "million"
        if re.search(r"\bin millions\b", l)
        else None
    )
    unit = re.search(
        r"\b(?:in|using)\s+(kg|kilograms?|km|kilometers?|hours?|seconds?|meters?|metres?|m\^3)\b", l
    )
    answer_type = (
        "structured"
        if re.search(r"\bjson\b", l)
        else "boolean"
        if re.search(r"\bboolean\b", l)
        else "date"
        if re.search(r"\b(?:return|give|provide)\b[^.?!]{0,25}\bdate\b", l)
        else "ordered_list"
        if re.search(r"\blist\b", l)
        and re.search(r"\border\b|\bchronological\b|\bascending\b|\bdescending\b", l)
        else "unordered_list"
        if re.search(r"\blist\b", l)
        else "integer"
        if only_number and "integer" in l
        else "number"
        if only_number
        else "unknown"
    )
    return {
        "answer_type": answer_type,
        "only_number": only_number,
        "omit_units": omit_units and not has_explanation,
        "include_units": bool(re.search(r"\b(?:include|including|with)\s+(?:the\s+)?units?\b", l)),
        "explanation": has_explanation,
        "precision": precision,
        "scale": scale,
        "requested_unit": unit.group(1) if unit else None,
        "ordering": "ordered"
        if re.search(r"\bin (?:ascending|descending|chronological|the specified|order)\b", l)
        else None,
        "delimiter": "," if re.search(r"comma[ -](?:separated|delimited)", l) else None,
        "no_whitespace": bool(re.search(r"\bno\s+(?:white\s*space|spaces?)\b", l)),
        "item_count": None,
        "exclusions": [],
        "requested_scope": None,
    }


def represent(raw, contract, evidence_refs=()):
    text = str(raw or "").strip()
    m = re.fullmatch(r"(" + _NUMBER + r")(?:\s*([A-Za-z]+(?:\^\d+)?))?", text)
    value = text
    unit = None
    render = text
    kind = contract.get("answer_type", "unknown")
    source_scale = None
    if not m and kind == "structured":
        try:
            import json

            value = json.loads(text)
        except (ValueError, TypeError):
            pass
    elif not m and kind == "boolean" and text.lower() in ("true", "false"):
        value = text.lower() == "true"
    elif (
        not m
        and kind in ("ordered_list", "unordered_list")
        and contract.get("delimiter") == ","
        and ";" in text
        and "\n" not in text
        and ":" not in text
        and not contract.get("explanation")
    ):
        parts = [x.strip() for x in text.split(";")]
        if 2 <= len(parts) <= 20 and all(x and len(x) <= 80 and "," not in x for x in parts):
            value = parts
            render = ("," if contract.get("no_whitespace") else ", ").join(parts)
    if m:
        value = m.group(1).replace(",", "")
        unit = m.group(2)
        source_scale = unit.lower() if unit and unit.lower() in ("thousand", "million") else None
        kind = "quantity" if unit and not source_scale else "decimal" if "." in value else "integer"
        unit_alias = {
            "kg": "kg",
            "kilogram": "kg",
            "kilograms": "kg",
            "km": "km",
            "kilometer": "km",
            "kilometers": "km",
            "hour": "hour",
            "hours": "hour",
            "second": "second",
            "seconds": "second",
            "meter": "m",
            "meters": "m",
            "metre": "m",
            "metres": "m",
        }
        requested_unit = contract.get("requested_unit")
        if (
            unit
            and not source_scale
            and requested_unit
            and unit_alias.get(unit.lower(), unit.lower())
            != unit_alias.get(requested_unit.lower(), requested_unit.lower())
        ):
            return _result(kind, value, text, unit, contract, text, evidence_refs, source_scale)
        if (
            not contract.get("explanation")
            and (contract.get("only_number") or contract.get("omit_units"))
            and not contract.get("include_units")
        ):
            try:
                n = Decimal(value)
                requested = contract.get("scale")
                if source_scale and requested:
                    factors = {"thousand": Decimal(1000), "million": Decimal(1000000)}
                    n = n * factors[source_scale] / factors[requested]
                    unit = None
                elif source_scale and not requested:
                    return _result(kind, value, text, unit, contract, text, evidence_refs, source_scale)
                if contract.get("precision") is not None:
                    n = n.quantize(Decimal(1).scaleb(-contract["precision"]), rounding=ROUND_HALF_UP)
                render = format(n if contract.get("precision") is not None else n.normalize(), "f")
            except (InvalidOperation, ValueError):
                render = text
    return _result(kind, value, text, unit, contract, render, evidence_refs, source_scale)


def _result(kind, value, raw, unit, contract, render, evidence, source_scale):
    return {
        "answer_type": kind,
        "semantic_value": value,
        "raw_semantic_answer": raw,
        "source_unit": unit,
        "requested_unit": contract.get("requested_unit"),
        "numeric_scale": source_scale,
        "precision": contract.get("precision"),
        "requested_scope": contract.get("requested_scope"),
        "item_count": contract.get("item_count"),
        "ordering": contract.get("ordering"),
        "delimiter": contract.get("delimiter"),
        "exclusions": contract.get("exclusions", []),
        "evidence_refs": list(evidence),
        "render_policy": "explicit_numeric" if render != raw else "preserve",
        "rendered_answer": render,
    }
