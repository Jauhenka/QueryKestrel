"""Bounded structural HTML extraction and deterministic quality assessment."""

import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup


def assess_quality(html, text):
    lower = (html or "").lower()
    content = " ".join((text or "").split())
    l = content.lower()
    if any(
        x in l
        for x in (
            "verify you are human",
            "captcha",
            "access denied",
            "sign in to continue",
            "subscribe to continue",
        )
    ):
        return {"category": "access_restricted", "browser_warranted": False}
    if len(content) < 80 and (
        "<script" in lower or "enable javascript" in lower or 'id="root"' in lower
    ):
        return {"category": "javascript_required", "browser_warranted": True}
    if not content:
        return {"category": "empty_content", "browser_warranted": False}
    if len(content) < 80:
        return {"category": "insufficient_content", "browser_warranted": False}
    return {"category": "usable", "browser_warranted": False}


def extract_html(html, url, max_chars=100000):
    html = str(html)
    input_truncated = len(html) > 2_000_000
    html = html[:2_000_000]
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True)[:300] if soup.title else ""

    def meta(*names):
        for name in names:
            x = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
            if x and x.get("content"):
                return x["content"][:100]
        return None

    published = meta("article:published_time", "datePublished", "date")
    modified = meta("article:modified_time", "dateModified")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    root = soup.select_one("article, main, [role=main]") or soup
    raw_headings = root.find_all(re.compile("^h[1-6]$"), limit=101)
    headings = [
        {"level": int(h.name[1]), "text": h.get_text(" ", strip=True)[:500]} for h in raw_headings[:100]
    ]
    tables = []
    raw_tables = root.find_all("table", limit=21)
    for i, t in enumerate(raw_tables[:20]):
        footnotes = [tr.get_text(" ", strip=True)[:500] for tr in t.select("tfoot tr")[:20]]
        data_rows = [tr for tr in t.find_all("tr", limit=122) if tr.find_parent("tfoot") is None]
        rows = [
            [c.get_text(" ", strip=True)[:300] for c in tr.find_all(["th", "td"], recursive=False)[:30]]
            for tr in data_rows
        ]
        rows = [r for r in rows if r]
        heads = rows.pop(0) if rows else []
        tables.append(
            {
                "index": i,
                "caption": t.caption.get_text(" ", strip=True)[:300] if t.caption else "",
                "columns": heads,
                "rows": rows[:100],
                "footnotes": footnotes,
                "truncated": len(rows) > 100,
                "location": f"table[{i}]",
            }
        )
    links = []
    seen = set()
    raw_links = root.find_all("a", href=True, limit=301)
    for a in raw_links[:300]:
        link = urljoin(url, a["href"])
        parsed = urlsplit(link)
        if parsed.scheme in ("http", "https") and parsed.hostname and link not in seen:
            links.append({"text": a.get_text(" ", strip=True)[:200], "url": link})
            seen.add(link)
    raw_paragraphs = root.find_all(["p", "li"], limit=1001)
    paragraphs = [p.get_text(" ", strip=True) for p in raw_paragraphs[:1000]]
    text = "\n".join(x for x in paragraphs if x) or root.get_text(" ", strip=True)
    truncated = (
        input_truncated
        or len(text) > max_chars
        or len(raw_headings) > 100
        or len(raw_tables) > 20
        or len(raw_links) > 300
        or len(links) > 100
        or len(raw_paragraphs) > 1000
        or any(t["truncated"] for t in tables)
    )
    return {
        "title": title,
        "url": url,
        "publication_date": published,
        "modified_date": modified,
        "headings": headings,
        "tables": tables,
        "links": links[:100],
        "text": text[:max_chars],
        "truncated": truncated,
    }
