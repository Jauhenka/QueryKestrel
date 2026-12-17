"""Per-task retrieval cache with bounded retries and conservative failures."""

import json
import re
from urllib.parse import urlsplit, urlunsplit


def normalize_url(url):
    if not isinstance(url, str) or any(ord(c) < 32 for c in url):
        raise ValueError("Invalid URL")
    p = urlsplit(url)
    if p.scheme.lower() not in ("http", "https") or not p.hostname or p.username or p.password:
        raise ValueError("Invalid URL")
    host = p.hostname.lower()
    host = "[" + host + "]" if ":" in host else host
    port = p.port
    netloc = host + (
        (":" + str(port))
        if port
        and not (
            (p.scheme.lower() == "https" and port == 443) or (p.scheme.lower() == "http" and port == 80)
        )
        else ""
    )
    return urlunsplit((p.scheme.lower(), netloc, p.path, p.query, p.fragment))


def classify_page_result(result):
    if not isinstance(result, str) or not result.strip():
        return "transient"
    try:
        data = json.loads(result)
        if isinstance(data, dict) and data.get("status") == "error":
            return (
                "transient"
                if data.get("category")
                in ("HTTP_TIMEOUT", "DNS_FAILURE", "CONNECTION_FAILURE", "RATE_LIMITED")
                else "permanent"
            )
    except (TypeError, ValueError):
        pass
    lower = result.lower()
    status = re.match(r"page retrieval unavailable:\s*http\s+(\d{3})", lower)
    if status:
        code = int(status.group(1))
        return "transient" if code == 429 or 500 <= code < 600 else "permanent"
    if lower.startswith(
        (
            "source blocked",
            "source withheld",
            "search blocked",
            "unsupported url",
            "page search returned no matches",
            "pdf search returned no matches",
        )
    ):
        return "permanent"
    if lower.startswith("page retrieval unavailable"):
        return (
            "transient" if re.search(r"timeout|connection|connecterror|gaierror", lower) else "permanent"
        )
    return "success"


def bounded_page_fetch(cache, url, find, remaining, reserve, run_with_timeout):
    available = remaining - reserve
    if available <= 0:
        raise TimeoutError("Time reserved for synthesis")
    return run_with_timeout(lambda: cache.get(url, find=find), min(35, available))


class TaskPageCache:
    def __init__(self, fetcher, can_retry=lambda: True):
        self.fetcher = fetcher
        self.can_retry = can_retry
        self.cache = {}

    def get(self, url, find=""):
        try:
            normalized = normalize_url(url)
        except (TypeError, ValueError):
            from querykestrel.retrieval import fetch_page

            return fetch_page(url, find)
        key = (normalized, find)
        if key in self.cache:
            return self.cache[key]

        def fetch():
            try:
                return self.fetcher(normalized, find=find) if find else self.fetcher(normalized)
            except (TimeoutError, ConnectionError) as exc:
                return "Page retrieval unavailable: " + type(exc).__name__ + "."

        result = fetch()
        kind = classify_page_result(result)
        if kind == "transient" and self.can_retry():
            result = fetch()
            kind = classify_page_result(result)
        if kind in ("success", "permanent"):
            self.cache[key] = result
        return result
