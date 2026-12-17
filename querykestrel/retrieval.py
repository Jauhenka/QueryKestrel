"""Structured, content-safe retrieval errors around the existing public backend."""

import json
import re
import socket
from urllib.parse import parse_qs, quote, unquote, urlsplit

import requests

from querykestrel import public_web


def classify_exception(exc):
    if isinstance(exc, requests.HTTPError):
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return {403: "HTTP_FORBIDDEN", 404: "HTTP_NOT_FOUND", 429: "RATE_LIMITED"}.get(code, "UNKNOWN")
    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return "HTTP_TIMEOUT"
    if (
        isinstance(exc, socket.gaierror)
        or "gaierror" in repr(exc).lower()
        or "name resolution" in str(exc).lower()
    ):
        return "DNS_FAILURE"
    if isinstance(exc, (requests.ConnectionError, ConnectionError)):
        return "CONNECTION_FAILURE"
    msg = str(exc).lower()
    if "blocked by benchmark integrity policy" in msg:
        return "CONTAMINATION_FILTER_REJECTION"
    if "unsupported url" in msg:
        return "INVALID_URL"
    if "size limit" in msg or "too large" in msg:
        return "RESPONSE_TOO_LARGE"
    if "content type" in msg:
        return "UNSUPPORTED_CONTENT_TYPE"
    if "empty" in msg or "no extractable text" in msg:
        return "EMPTY_CONTENT"
    if "extract" in msg:
        return "CONTENT_EXTRACTION_FAILURE"
    return "UNKNOWN"


def failure(category):
    return json.dumps(
        {
            "status": "error",
            "category": category,
            "suggestion": "Use a different legitimate source or refine the research query.",
        }
    )


def fetch_page(url, find=""):
    try:
        if not isinstance(url, str):
            return failure("INVALID_URL")
        p = urlsplit(url)
        if p.scheme.lower() not in ("http", "https"):
            return failure("UNSUPPORTED_SCHEME" if p.scheme else "INVALID_URL")
        if not p.hostname or p.username or p.password or any(ord(c) < 32 for c in url):
            return failure("INVALID_URL")
        if not isinstance(find, str) or len(find) > 200:
            return failure("INVALID_URL")
        try:
            final, content_type, content = public_web._download_public(url)
        except Exception as first:
            match = re.fullmatch(r"([a-z][a-z0-9-]{0,19})\.wikipedia\.org", p.hostname or "")
            if not (
                match and p.scheme == "https" and p.path.startswith("/wiki/") and p.path[len("/wiki/") :]
            ):
                raise
            try:
                fallback = (
                    "https://api.wikimedia.org/core/v1/wikipedia/"
                    + match.group(1)
                    + "/page/"
                    + quote(unquote(p.path[len("/wiki/") :]), safe="")
                    + "/html"
                )
                final, content_type, content = public_web._download_public(fallback)
            except Exception:
                raise first
        params = parse_qs(p.query)
        if (
            re.fullmatch(r"[a-z][a-z0-9-]{0,19}\.wikipedia\.org", p.hostname or "")
            and p.path == "/w/index.php"
            and params.get("oldid")
            and params.get("title")
            and "html" in content_type
        ):
            heading = public_web.BeautifulSoup(content, "html.parser").find(id="firstHeading")
            if heading:
                actual = " ".join(heading.get_text(" ", strip=True).replace("_", " ").split()).casefold()
                expected = " ".join(params["title"][0].replace("_", " ").split()).casefold()
                if actual != expected:
                    return failure("CONTENT_EXTRACTION_FAILURE")
        result = public_web._extract(content, content_type, unquote(p.fragment), find.strip())
        if not result.strip():
            return failure("EMPTY_CONTENT")
        return result
    except Exception as exc:
        return failure(classify_exception(exc))
