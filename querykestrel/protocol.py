"""Bounded recovery of unambiguous, schema-validated tool-call text."""

import json
import re
import xml.etree.ElementTree as ET


def validate_call(name, arguments, schemas):
    spec = next(
        (x.get("function", {}) for x in schemas if x.get("function", {}).get("name") == name), None
    )
    if not spec or not isinstance(arguments, dict):
        return False
    params = spec.get("parameters", {})
    properties = params.get("properties", {})
    if set(params.get("required", [])) - set(arguments) or set(arguments) - set(properties):
        return False
    return all(
        properties[k].get("type") == "string" and isinstance(v, str) and len(v) <= 10000
        for k, v in arguments.items()
    )


def recover_tool_calls(text, schemas, finish_reason):
    if (
        finish_reason not in (None, "stop")
        or not isinstance(text, str)
        or not text.strip()
        or len(text) > 20000
    ):
        return None
    text = text.strip()
    calls = []
    try:
        if text.startswith("{"):
            obj = json.loads(text)
            if (
                not isinstance(obj, dict)
                or set(obj) != {"tool_calls"}
                or not isinstance(obj["tool_calls"], list)
            ):
                return None
            for item in obj["tool_calls"]:
                if not isinstance(item, dict) or set(item) != {"name", "arguments"}:
                    return None
                calls.append({"name": item["name"], "arguments": item["arguments"]})
        else:
            if "<!" in text or "<?" in text:
                return None
            cleaned = re.sub(r"(<\s*/?\s*)[|｜]DSML[|｜]", r"\1", text, flags=re.I)
            root = ET.fromstring(cleaned)
            if (
                root.tag not in ("function_calls", "tool_calls")
                or root.attrib
                or (root.text or "").strip()
            ):
                return None
            for invoke in root:
                if (
                    invoke.tag != "invoke"
                    or set(invoke.attrib) != {"name"}
                    or (invoke.text or "").strip()
                    or (invoke.tail or "").strip()
                ):
                    return None
                args = {}
                for param in invoke:
                    if (
                        param.tag != "parameter"
                        or set(param.attrib) - {"name", "string"}
                        or "name" not in param.attrib
                        or len(param)
                        or (param.tail or "").strip()
                    ):
                        return None
                    if (
                        param.attrib.get("string", "true").lower() != "true"
                        or param.attrib["name"] in args
                    ):
                        return None
                    args[param.attrib["name"]] = param.text or ""
                calls.append({"name": invoke.attrib["name"], "arguments": args})
    except (ValueError, TypeError, ET.ParseError):
        return None
    if not 1 <= len(calls) <= 4 or not all(
        validate_call(c["name"], c["arguments"], schemas) for c in calls
    ):
        return None
    return calls
