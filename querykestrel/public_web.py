"""Bounded retrieval and extraction of public HTML and PDF sources."""

import io
import ipaddress
import json
import re
import socket
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

from querykestrel.basics import search_web as primary_search

MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 10000
USER_AGENT = "QueryKestrel/1.0 (educational research)"


def fetch_wikipedia_revision(language, title, cutoff, find=""):
    """Resolve and retrieve an article revision at or before a UTC calendar date."""
    from datetime import date

    try:
        if not isinstance(language, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,19}", language):
            raise ValueError()
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError()
        if not isinstance(find, str) or len(find) > 200:
            raise ValueError()
        end = date.fromisoformat(cutoff).isoformat() + "T23:59:59Z"
        params = urlencode(
            {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "prop": "revisions",
                "titles": title,
                "rvprop": "ids|timestamp",
                "rvlimit": "1",
                "rvstart": end,
                "rvdir": "older",
            }
        )
        _, _, body = _download_public("https://" + language + ".wikipedia.org/w/api.php?" + params)
        pages = json.loads(body)["query"]["pages"]
        page = pages[0]
        revision = page["revisions"][0]
        rid = revision["revid"]
        timestamp = revision["timestamp"]
        actual_title = page["title"]
        if type(rid) is not int or rid <= 0 or not isinstance(timestamp, str) or timestamp > end:
            raise ValueError()
        url = (
            "https://"
            + language
            + ".wikipedia.org/w/index.php?"
            + urlencode({"title": actual_title, "oldid": rid})
        )
        text = fetch_page(url, find=find)
        if text.lower().startswith(
            ("page retrieval unavailable", "unsupported url", "page search returned no matches")
        ):
            raise ValueError()
        record = {
            "title": actual_title,
            "revision_id": rid,
            "timestamp": timestamp,
            "url": url,
            "text": text,
            "text_truncated": False,
        }
        encoded = json.dumps(record, ensure_ascii=False)
        if len(encoded) > MAX_TEXT:
            record["text_truncated"] = True
            low, high = 0, len(text)
            while low < high:
                mid = (low + high + 1) // 2
                record["text"] = text[:mid]
                if len(json.dumps(record, ensure_ascii=False)) <= MAX_TEXT:
                    low = mid
                else:
                    high = mid - 1
            record["text"] = text[:low]
            encoded = json.dumps(record, ensure_ascii=False)
            if len(encoded) > MAX_TEXT:
                raise ValueError("Revision metadata exceeds output limit")
        return encoded
    except Exception:
        return "Historical Wikipedia retrieval unavailable."


def _download_public(url):
    for _ in range(5):
        parsed = urlparse(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Unsupported URL")
        addresses = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
            raise ValueError("Unsupported URL")
        with requests.get(
            url, headers={"User-Agent": USER_AGENT}, timeout=(10, 30), stream=True, allow_redirects=False
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            chunks = []
            size = 0
            for chunk in response.iter_content(65536):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError("Download exceeds size limit")
                chunks.append(chunk)
            return url, response.headers.get("Content-Type", "").lower(), b"".join(chunks)
    raise ValueError("Too many redirects")


def _extract(content, content_type, fragment="", find=""):
    if content.startswith(b"%PDF-") or "application/pdf" in content_type:
        from pypdf import PdfReader

        pdf = PdfReader(io.BytesIO(content))
        if find:
            parts = []
            for i, page in enumerate(pdf.pages):
                if i >= 50:
                    break
                page_text = page.extract_text() or ""
                index = page_text.lower().find(find.lower())
                if index >= 0:
                    parts.append(f"Page {i + 1}: " + page_text[max(0, index - 500) : index + 2500])
                    if sum(map(len, parts)) >= MAX_TEXT:
                        break
            return (
                "\n".join(parts)[:MAX_TEXT]
                if parts
                else "PDF search returned no matches in the first 50 pages."
            )
        parts = []
        size = 0
        for i, page in enumerate(pdf.pages):
            if i >= 50 or size >= MAX_TEXT:
                break
            text = page.extract_text() or ""
            piece = f"Page {i + 1}: {text}\n"
            parts.append(piece)
            size += len(piece)
        result = "".join(parts).strip()
        if not result or not any(x.strip().split(":", 1)[-1].strip() for x in parts):
            raise ValueError("PDF has no extractable text")
        return result[:MAX_TEXT]
    if content_type and not any(x in content_type for x in ("html", "text/plain", "application/xhtml")):
        raise ValueError("Unsupported source content type")
    soup = BeautifulSoup(content, "html.parser")
    preview = soup.get_text(" ", strip=True)[:4000].casefold()
    if re.search(r"warning:\s*target url returned error\s+[45]\d\d\b", preview):
        raise ValueError("Upstream source returned an error")
    if ("complete the following challenge" in preview and "human" in preview) or (
        "verify you are human" in preview and ("captcha" in preview or "security" in preview)
    ):
        raise ValueError("Source requires a human challenge")
    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()
    if fragment and not find:
        target = soup.find(id=fragment)
        heading = None
        if target:
            if target.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                heading = target
            else:
                heading = target.find_parent(re.compile(r"^h[1-6]$")) or target.find(
                    re.compile(r"^h[1-6]$")
                )
        if heading:
            parts = []
            size = 0
            level = int(heading.name[1])
            for node in heading.next_elements:
                if (
                    isinstance(node, Tag)
                    and node.name in ("h1", "h2", "h3", "h4", "h5", "h6")
                    and int(node.name[1]) <= level
                ):
                    break
                if isinstance(node, NavigableString):
                    text = str(node).strip()
                    if text:
                        parts.append(text)
                        size += len(text) + 1
                        if size >= MAX_TEXT:
                            break
            if parts:
                return " ".join(parts)[:MAX_TEXT]
    # Prefer the document's primary content before applying the output limit.
    # Keep whole-page searches and fragment handling unchanged so matches are not lost.
    root = soup
    if not find and not fragment:
        for selector in (".mt-content-container", "article", "main", '[role="main"]'):
            matches = soup.select(selector)
            if len(matches) == 1 and matches[0].get_text(" ", strip=True):
                root = matches[0]
                break
    for row in root.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        if cells:
            row.replace_with("\n" + " | ".join(cell.get_text(" ", strip=True) for cell in cells) + "\n")
    result = root.get_text(" ", strip=True)
    if not result:
        raise ValueError("Source extraction was empty")
    if find:
        parts = []
        for match in re.finditer(re.escape(find), result, re.IGNORECASE):
            parts.append(result[max(0, match.start() - 500) : match.end() + 2500])
            if sum(map(len, parts)) >= MAX_TEXT:
                break
        return "\n".join(parts)[:MAX_TEXT] if parts else "Page search returned no matches."
    return result[:MAX_TEXT]


def fetch_page(url, find=""):
    try:
        if not isinstance(find, str) or len(find) > 200:
            raise ValueError("Invalid PDF search term")
        find = find.strip()
        final, content_type, content = _download_public(url)
        parsed = urlparse(url)
        params = parse_qs(parsed.query)
        if (
            re.fullmatch(r"[a-z][a-z0-9-]{0,19}\.wikipedia\.org", parsed.hostname or "")
            and parsed.path == "/w/index.php"
            and params.get("oldid")
            and params.get("title")
            and ("html" in content_type)
        ):
            soup = BeautifulSoup(content, "html.parser")
            heading = soup.find(id="firstHeading")
            if heading:
                actual = " ".join(heading.get_text(" ", strip=True).replace("_", " ").split()).casefold()
                expected = " ".join(params["title"][0].replace("_", " ").split()).casefold()
                if actual != expected:
                    return "Page retrieval unavailable: revision belongs to a different article; oldid is a revision ID, not a year."
        return _extract(content, content_type, unquote(parsed.fragment), find)
    except Exception as first:
        # Wikimedia's public HTML API is a fallback for article pages only.
        parsed = urlparse(url)
        m = re.fullmatch(r"([a-z][a-z0-9-]{0,19})\.wikipedia\.org", parsed.hostname or "")
        if (
            m
            and parsed.scheme == "https"
            and not parsed.username
            and not parsed.password
            and parsed.path.startswith("/wiki/")
        ):
            title = unquote(parsed.path[len("/wiki/") :])
            if title:
                try:
                    fallback = (
                        "https://api.wikimedia.org/core/v1/wikipedia/"
                        + m.group(1)
                        + "/page/"
                        + quote(title, safe="")
                        + "/html"
                    )
                    _, content_type, content = _download_public(fallback)
                    return _extract(content, content_type, unquote(parsed.fragment), find)
                except Exception:
                    pass
        if isinstance(first, requests.HTTPError):
            status = first.response.status_code if first.response is not None else "unknown"
            return f"Page retrieval unavailable: HTTP {status}."
        return "Page retrieval unavailable: " + type(first).__name__ + "."


def search_web(query, language=None):
    """Use general search, with a language-specific Wikipedia fallback."""
    if language is not None and (
        not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})?", language)
    ):
        raise ValueError("Invalid Wikipedia language code")
    explicit_language = language is not None

    def general_search():
        try:
            result = primary_search(query)
            parsed = json.loads(result)
            if isinstance(parsed, list) and parsed:
                return result
        except (ValueError, TypeError):
            pass
        # Quoted multi-word phrases are often too restrictive for historical sources.
        relaxed = re.sub(r'["\u201c\u201d]', "", query)
        if relaxed != query:
            try:
                result = primary_search(relaxed)
                parsed = json.loads(result)
                if isinstance(parsed, list) and parsed:
                    return result
            except (ValueError, TypeError):
                pass

    if language is None:
        result = general_search()
        if result:
            return result
    language = language or "en"
    try:
        params = urlencode(
            {"action": "query", "list": "search", "format": "json", "srlimit": "5", "srsearch": query}
        )
        _, _, body = _download_public("https://" + language + ".wikipedia.org/w/api.php?" + params)
        pages = json.loads(body).get("query", {}).get("search", [])
        results = [
            {
                "title": p["title"],
                "href": "https://"
                + language
                + ".wikipedia.org/wiki/"
                + quote(p["title"].replace(" ", "_"), safe=""),
                "body": BeautifulSoup(p.get("snippet", ""), "html.parser").get_text(" ", strip=True),
            }
            for p in pages
            if p.get("title")
        ]
        if results:
            return json.dumps(results, ensure_ascii=False)
    except Exception:
        pass
    if explicit_language:
        result = general_search()
        if result:
            return result
    return "Web search unavailable or returned no results."
