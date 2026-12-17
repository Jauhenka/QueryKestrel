"""Lightweight, consistent benchmark leakage controls."""

import json
import re
from urllib.parse import unquote, urlparse


def blocked_query(query, question, task_id):
    q = " ".join(str(query).lower().split())
    return bool(
        (task_id and task_id.lower() in q)
        or re.search(r"\bgaia\b.{0,60}\b(answer|solution|benchmark|dataset|leaderboard)", q)
        or re.search(r"\b(answer|solution)\w*\s+(key|collection)", q)
        or (len(question) >= 40 and question.lower().strip() in q)
    )


def blocked_url(url):
    p = urlparse(str(url))
    host = (p.hostname or "").lower()
    path = unquote(p.path).lower()
    if host.endswith("huggingface.co") and (
        "gaia-benchmark" in path or "/datasets/" in path and "gaia" in path
    ):
        return True
    if (
        host in ("github.com", "raw.githubusercontent.com", "gitlab.com")
        and "gaia" in path
        and re.search(r"benchmark|answer|solution|leaderboard|gaia", path)
    ):
        return True
    return bool(
        re.search(r"gaia.{0,30}(answer|solution|benchmark)|(answer|solution).{0,30}gaia", host + path)
    )


def question_overlap(text, question):
    def words(s):
        return re.findall(r"[a-z0-9]+", str(s).lower())

    q = words(question)
    t = " ".join(words(text))
    return len(q) >= 10 and any(" ".join(q[i : i + 10]) in t for i in range(len(q) - 9))


def filter_search(raw, question):
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return "Search results unavailable or could not be checked.", []
    if not isinstance(items, list):
        return "Search results unavailable or could not be checked.", []
    clean = []
    findings = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("href") or item.get("url") or ""
        reason = (
            "blocked_source"
            if blocked_url(url)
            else "question_overlap"
            if question_overlap(json.dumps(item), question)
            else None
        )
        if reason:
            findings.append(
                {"url": url, "indicator": reason, "returned_by_search": True, "entered_context": False}
            )
        else:
            clean.append(item)
    return json.dumps(clean, ensure_ascii=False), findings
