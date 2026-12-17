"""Bounded specialist source discovery; all network access uses the guarded downloader."""

import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from querykestrel.integrity import blocked_query, blocked_url, question_overlap
from querykestrel.security import validate_url

CATEGORIES = {"web", "academic", "archive", "software", "books", "knowledge", "geographic", "auto"}
DEFAULTS = {
    "web": ["existing", "brave"],
    "academic": ["openalex", "crossref"],
    "archive": ["wayback"],
    "software": ["github"],
    "books": ["openlibrary"],
    "knowledge": ["wikidata"],
    "geographic": ["wikidata"],
}
LIMITATIONS = {
    "crossref": "Metadata coverage is incomplete; records do not establish full-text claims.",
    "openalex": "Indexed works and author identifiers can be incomplete or ambiguous; publication dates may refer to different versions.",
    "wayback": "Capture time is not publication time; archive availability and exclusions apply.",
    "github": "Public repository metadata and version-specific records only; source content is untrusted.",
    "openlibrary": "Work and edition metadata may differ; content claims require an accessible excerpt or full text.",
    "wikidata": "Statements can be incomplete, outdated or disputed; resolve entity identity and temporal scope.",
    "brave": "Search snippets are discovery leads, not evidence of a claim.",
    "existing": "Search snippets are discovery leads, not evidence of a claim.",
}


def route_category(query):
    q = str(query).lower()
    if re.search(r"\bdoi\b|10\.\d{4,9}/|\bpaper\b|\bjournal\b|publication|\borcid\b", q):
        return "academic"
    if re.search(r"\bgithub\b|\brepository\b|\brelease\b|\bcommit\b|\btag\b", q):
        return "software"
    if re.search(r"\bisbn\b|\bedition\b|\bbook\b|\bpublisher\b", q):
        return "books"
    if re.search(r"\barchive\b|\bwayback\b|\bsnapshot\b", q):
        return "archive"
    if re.search(r"\bcoordinates\b|\blatitude\b|\blongitude\b|\bgeograph", q):
        return "geographic"
    if re.search(r"\bwikidata\b|\bqid\b", q):
        return "knowledge"
    return "web"


def canonicalize(url):
    p = urlsplit(str(url))
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(p.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid")
        ]
    )
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path or "/", query, ""))


def _date(value):
    if not value:
        return ""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?)?", value):
        raise ValueError("INVALID_DATE")
    if len(value) == 4:
        datetime.strptime(value, "%Y")
    elif len(value) == 7:
        datetime.strptime(value, "%Y-%m")
    else:
        datetime.strptime(value, "%Y-%m-%d")
    return value


def _name(a):
    return " ".join(str(a.get(x, "")).strip() for x in ("given", "family")).strip() or str(
        a.get("name", "")
    )


def _str(x, n=400):
    return str(x or "")[:n]


def _clean_id(x):
    return _str(x, 200).strip()


class DiscoverySession:
    def __init__(
        self,
        download,
        existing=None,
        allowed=lambda url: True,
        question="",
        task_id="",
        env=None,
        providers=None,
        max_requests=16,
        max_results=10,
        max_fallbacks=2,
        deadline=None,
    ):
        self.download = download
        self.existing = existing
        self.allowed = allowed
        self.question = question
        self.task_id = task_id
        self.env = dict(os.environ if env is None else env)
        self.providers = providers or DEFAULTS
        self.max_requests = max(0, min(int(max_requests), 32))
        self.max_results = max(1, min(int(max_results), 10))
        self.max_fallbacks = max(0, min(int(max_fallbacks), 2))
        self.deadline = deadline
        self.requests = 0
        self.provider_counts = {}
        self.events = []
        self.cache = {}
        self.filtered = 0

    def _url_allowed(self, url):
        try:
            validate_url(url, resolve=False)
            return bool(self.allowed(url)) and not blocked_url(url)
        except (ValueError, TypeError):
            return False

    def _request(self, name, url, headers=None):
        if self.requests >= self.max_requests:
            raise ValueError("BUDGET_EXHAUSTED")
        if self.provider_counts.get(name, 0) >= 4:
            raise ValueError("PROVIDER_BUDGET_EXHAUSTED")
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise ValueError("DEADLINE_EXHAUSTED")
        host = urlsplit(url).hostname
        allowed = {
            "brave": "api.search.brave.com",
            "crossref": "api.crossref.org",
            "openalex": "api.openalex.org",
            "wayback": "web.archive.org",
            "github": "api.github.com",
            "openlibrary": "openlibrary.org",
            "wikidata": "www.wikidata.org",
        }
        if host != allowed.get(name) or urlsplit(url).scheme != "https":
            raise ValueError("INVALID_PROVIDER_ENDPOINT")
        self.requests += 1
        self.provider_counts[name] = self.provider_counts.get(name, 0) + 1
        start = time.monotonic()
        try:
            _, ctype, body, _ = self.download(url, headers or {})
            data = json.loads(body)
            self.events.append(
                {
                    "provider": name,
                    "outcome": "ok",
                    "duration_ms": round((time.monotonic() - start) * 1000),
                    "records": None,
                }
            )
            return data
        except Exception as exc:
            code = str(exc) if isinstance(exc, ValueError) and str(exc).isupper() else "UNAVAILABLE"
            status = (
                (
                    "AUTH_FAILURE"
                    if code == "HTTP_FORBIDDEN"
                    and name in ("brave", "openalex", "github")
                    and bool(headers)
                    else code
                )
                if code
                in (
                    "RATE_LIMITED",
                    "HTTP_FORBIDDEN",
                    "HTTP_NOT_FOUND",
                    "BUDGET_EXHAUSTED",
                    "DEADLINE_EXHAUSTED",
                )
                else "UNAVAILABLE"
            )
            self.events.append(
                {
                    "provider": name,
                    "outcome": status,
                    "duration_ms": round((time.monotonic() - start) * 1000),
                }
            )
            raise ValueError(status) from None

    def _entry(self, provider, category, url, title, **extra):
        if not self._url_allowed(url):
            self.filtered += 1
            return None
        item = {
            "provider": provider,
            "category": category,
            "url": canonicalize(url),
            "title": _str(title, 300),
            "evidence_type": "search_result" if provider in ("brave", "existing") else "metadata",
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "limitations": [LIMITATIONS[provider]],
            **extra,
        }
        if question_overlap(json.dumps(item, ensure_ascii=False), self.question):
            self.filtered += 1
            return None
        return item

    def _run(self, name, q, category, request):
        n = min(self.max_results, max(1, int(request.get("limit", self.max_results))))
        if name == "existing":
            if not self.existing:
                raise ValueError("UNAVAILABLE")
            if self.requests >= self.max_requests:
                raise ValueError("BUDGET_EXHAUSTED")
            out, used = self.existing(q, self.max_requests - self.requests)
            self.requests += used
            self.provider_counts[name] = self.provider_counts.get(name, 0) + used
            self.events.append(
                {
                    "provider": name,
                    "outcome": out.get("status", "unknown"),
                    "records": len(out.get("results", [])),
                }
            )
            return [
                self._entry(
                    name,
                    category,
                    x.get("url") or x.get("href"),
                    x.get("title"),
                    snippet=_str(x.get("snippet"), 500),
                )
                for x in out.get("results", [])[:n]
            ]
        if name == "brave":
            key = self.env.get("BRAVE_API_KEY") or self.env.get("BRAVE_SEARCH_API_KEY")
            if not key:
                raise ValueError("AUTH_REQUIRED")
            query = q + (" site:" + request["domain"] if request.get("domain") else "")
            data = self._request(
                name,
                "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": query, "count": n}),
                {"X-Subscription-Token": key, "Accept": "application/json"},
            )
            return [
                self._entry(
                    name, category, x.get("url"), x.get("title"), snippet=_str(x.get("description"), 500)
                )
                for x in (data.get("web") or {}).get("results", [])[:n]
            ]
        if name == "crossref":
            params = {"query.bibliographic": q, "rows": n}
            filters = []
            if request.get("after"):
                filters.append("from-pub-date:" + request["after"])
            if request.get("before"):
                filters.append("until-pub-date:" + request["before"])
            if filters:
                params["filter"] = ",".join(filters)
            if self.env.get("CROSSREF_CONTACT_EMAIL"):
                params["mailto"] = self.env["CROSSREF_CONTACT_EMAIL"]
            data = self._request(name, "https://api.crossref.org/works?" + urlencode(params))
            items = (data.get("message") or {}).get("items", [])
            out = []
            for x in items[:n]:
                doi = _clean_id(x.get("DOI"))
                dates = (x.get("published") or x.get("issued") or {}).get("date-parts", [])
                published = "-".join(str(i).zfill(2) for i in dates[0]) if dates else ""
                titles = x.get("title") or []
                venue = x.get("container-title") or []
                out.append(
                    self._entry(
                        name,
                        category,
                        "https://doi.org/" + quote(doi, safe="/"),
                        titles[0] if titles else "",
                        identifier=doi,
                        authors=[_name(a) for a in x.get("author", [])[:30]],
                        publication_date=published,
                        venue=_str(venue[0] if venue else ""),
                        work_type=_str(x.get("type")),
                        full_text_links=[
                            y.get("URL")
                            for y in x.get("link", [])[:5]
                            if self._url_allowed(y.get("URL", ""))
                        ],
                    )
                )
            return out
        if name == "openalex":
            params = {"search": q, "per-page": n}
            key = self.env.get("OPENALEX_API_KEY")
            if key:
                params["api_key"] = key
            fil = []
            if request.get("after"):
                fil.append("from_publication_date:" + request["after"])
            if request.get("before"):
                fil.append("to_publication_date:" + request["before"])
            if fil:
                params["filter"] = ",".join(fil)
            data = self._request(name, "https://api.openalex.org/works?" + urlencode(params))
            out = []
            for x in data.get("results", [])[:n]:
                url = x.get("doi") or x.get("id")
                authors = [
                    _str((a.get("author") or {}).get("display_name"))
                    for a in x.get("authorships", [])[:30]
                ]
                ids = [_str((a.get("author") or {}).get("id")) for a in x.get("authorships", [])[:30]]
                oa = x.get("open_access") or {}
                oaurl = oa.get("oa_url")
                out.append(
                    self._entry(
                        name,
                        category,
                        url,
                        x.get("display_name"),
                        identifier=_str(x.get("id")),
                        doi=_str(x.get("doi")),
                        authors=authors,
                        author_ids=ids,
                        publication_date=_str(x.get("publication_date")),
                        work_type=_str(x.get("type")),
                        open_access=bool(oa.get("is_oa")),
                        full_text_links=[oaurl] if oaurl and self._url_allowed(oaurl) else [],
                    )
                )
            return out
        if name == "wayback":
            if not self._url_allowed(q):
                raise ValueError("INVALID_QUERY")
            params = {
                "url": q,
                "output": "json",
                "fl": "timestamp,original,statuscode",
                "filter": "statuscode:200",
                "limit": n,
                "collapse": "timestamp:8",
            }
            if request.get("before"):
                params["to"] = request["before"].replace("-", "") + (
                    "235959" if len(request["before"]) == 10 else ""
                )
            if request.get("after"):
                params["from"] = request["after"].replace("-", "")
            data = self._request(name, "https://web.archive.org/cdx/search/cdx?" + urlencode(params))
            rows = data[1:] if isinstance(data, list) and data and isinstance(data[0], list) else []
            out = []
            for row in rows:
                if len(row) < 3:
                    continue
                stamp, orig, status = row[:3]
                if not re.fullmatch(r"\d{14}", stamp) or status != "200" or not self._url_allowed(orig):
                    continue
                if request.get("before") and stamp[: len(request["before"].replace("-", ""))] > request[
                    "before"
                ].replace("-", ""):
                    continue
                if request.get("after") and stamp[: len(request["after"].replace("-", ""))] < request[
                    "after"
                ].replace("-", ""):
                    continue
                out.append(
                    self._entry(
                        name,
                        category,
                        "https://web.archive.org/web/" + stamp + "/" + orig,
                        "Archived snapshot",
                        archive_timestamp=stamp,
                        original_url=orig,
                        evidence_type="archive_index",
                    )
                )
            return out
        if name == "github" and request.get("operation") in (
            "release",
            "releases",
            "tags",
            "file",
            "commit",
        ):
            owner = request.get("owner", "")
            repo = request.get("repo", "")
            ref = request.get("ref", "")
            operation = request["operation"]
            path = request.get("path", "")
            if not all(
                isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", v) and v not in (".", "..")
                for v in (owner, repo)
            ):
                raise ValueError("INVALID_QUERY")
            if blocked_url("https://github.com/" + owner + "/" + repo):
                raise ValueError("CONTAMINATION_FILTER_REJECTION")
            if operation in ("release", "file", "commit") and (
                not isinstance(ref, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", ref)
                or ".." in ref
            ):
                raise ValueError("INVALID_QUERY")
            base = "https://api.github.com/repos/" + quote(owner) + "/" + quote(repo)
            headers = {"Accept": "application/vnd.github+json"}
            if self.env.get("GITHUB_TOKEN"):
                headers["Authorization"] = "Bearer " + self.env["GITHUB_TOKEN"]
            if operation == "release":
                endpoint = base + "/releases/tags/" + quote(ref, safe="")
            elif operation == "releases":
                endpoint = base + "/releases?" + urlencode({"per_page": n})
            elif operation == "tags":
                endpoint = base + "/tags?" + urlencode({"per_page": n})
            elif operation == "commit":
                endpoint = base + "/commits/" + quote(ref, safe="")
            else:
                if (
                    not isinstance(path, str)
                    or not path
                    or len(path) > 300
                    or path.startswith("/")
                    or any(x in (".", "..", "") for x in path.split("/"))
                    or not re.fullmatch(r"[A-Za-z0-9_./-]+", path)
                ):
                    raise ValueError("INVALID_QUERY")
                endpoint = base + "/contents/" + quote(path, safe="/") + "?" + urlencode({"ref": ref})
            data = self._request(name, endpoint, headers)
            values = data if isinstance(data, list) else [data]
            out = []
            for x in values[:n]:
                url = x.get("html_url") or "https://github.com/" + owner + "/" + repo + "/tree/" + quote(
                    ref or x.get("name", ""), safe=""
                )
                text = _str(x.get("body"), 2000)
                if operation == "file" and x.get("encoding") == "base64":
                    import base64

                    try:
                        text = base64.b64decode(
                            "".join(str(x.get("content", "")).split()), validate=True
                        ).decode("utf-8")[:12000]
                    except (ValueError, UnicodeDecodeError):
                        raise ValueError("UNSUPPORTED_FILE_CONTENT")
                commit = x.get("commit") or {}
                commit = commit if isinstance(commit, dict) else {}
                if question_overlap(text, self.question):
                    self.filtered += 1
                    continue
                out.append(
                    self._entry(
                        name,
                        category,
                        url,
                        x.get("name") or x.get("tag_name") or path,
                        identifier=owner + "/" + repo,
                        version=_str(x.get("tag_name") or ref or x.get("name")),
                        commit_sha=_str(x.get("sha") or commit.get("sha")),
                        published_at=_str(x.get("published_at")),
                        description=text,
                        record_scope=operation,
                    )
                )
            return out
        if name == "github":
            params = {"q": q, "per_page": n}
            headers = {"Accept": "application/vnd.github+json"}
            if self.env.get("GITHUB_TOKEN"):
                headers["Authorization"] = "Bearer " + self.env["GITHUB_TOKEN"]
            data = self._request(
                name, "https://api.github.com/search/repositories?" + urlencode(params), headers
            )
            return [
                self._entry(
                    name,
                    category,
                    x.get("html_url"),
                    x.get("full_name"),
                    identifier=_str(x.get("full_name")),
                    description=_str(x.get("description"), 500),
                    default_branch=_str(x.get("default_branch")),
                )
                for x in data.get("items", [])[:n]
            ]
        if name == "openlibrary" and request.get("operation") in ("edition", "work"):
            ident = request.get("entity_id", "")
            scope = request["operation"]
            suffix = "M" if scope == "edition" else "W"
            if not isinstance(ident, str) or not re.fullmatch(r"OL[0-9]+" + suffix, ident):
                raise ValueError("INVALID_QUERY")
            key = ("/books/" if scope == "edition" else "/works/") + ident
            data = self._request(name, "https://openlibrary.org" + key + ".json")
            return [
                self._entry(
                    name,
                    category,
                    "https://openlibrary.org" + key,
                    data.get("title"),
                    identifier=key,
                    record_scope=scope,
                    publication_date=_str(data.get("publish_date")),
                    publishers=data.get("publishers", [])[:10],
                    work_ids=[x.get("key") for x in data.get("works", [])[:10] if isinstance(x, dict)],
                )
            ]
        if name == "openlibrary":
            data = self._request(
                name,
                "https://openlibrary.org/search.json?"
                + urlencode(
                    {
                        "q": q,
                        "limit": n,
                        "fields": "key,title,author_name,first_publish_year,edition_count,isbn,publisher",
                    }
                ),
            )
            out = []
            for x in data.get("docs", [])[:n]:
                key = _str(x.get("key"))
                url = "https://openlibrary.org" + key if key.startswith(("/works/", "/books/")) else ""
                out.append(
                    self._entry(
                        name,
                        category,
                        url,
                        x.get("title"),
                        identifier=key,
                        authors=x.get("author_name", [])[:20],
                        publication_year=x.get("first_publish_year"),
                        edition_count=x.get("edition_count"),
                        isbn=x.get("isbn", [])[:8],
                        publishers=x.get("publisher", [])[:8],
                        record_scope="edition" if key.startswith("/books/") else "work",
                    )
                )
            return out
        if name == "wikidata" and request.get("operation") == "entity":
            ident = request.get("entity_id", "")
            props = request.get("properties", [])
            if (
                not isinstance(ident, str)
                or not re.fullmatch(r"Q[1-9][0-9]{0,11}", ident)
                or not isinstance(props, list)
                or len(props) > 10
                or any(not isinstance(p, str) or not re.fullmatch(r"P[1-9][0-9]{0,8}", p) for p in props)
            ):
                raise ValueError("INVALID_QUERY")
            data = self._request(
                name, "https://www.wikidata.org/wiki/Special:EntityData/" + ident + ".json"
            )
            entity = (data.get("entities") or {}).get(ident, {})
            if not entity:
                return []
            lang = request.get("language") or "en"
            label = (entity.get("labels", {}).get(lang) or {}).get("value", ident)
            allclaims = entity.get("claims") or {}
            selected = {p: allclaims.get(p, [])[:10] for p in props}
            if len(json.dumps(selected, ensure_ascii=False)) > 20000:
                raise ValueError("RESPONSE_TOO_LARGE")
            return [
                self._entry(
                    name,
                    category,
                    "https://www.wikidata.org/wiki/" + ident,
                    label,
                    identifier=ident,
                    evidence_type="structured_statement",
                    claims=selected,
                    record_scope="entity",
                )
            ]
        if name == "wikidata":
            lang = request.get("language") or "en"
            data = self._request(
                name,
                "https://www.wikidata.org/w/api.php?"
                + urlencode(
                    {
                        "action": "wbsearchentities",
                        "search": q,
                        "language": lang,
                        "format": "json",
                        "limit": n,
                    }
                ),
            )
            return [
                self._entry(
                    name,
                    category,
                    x.get("concepturi") or ("https://www.wikidata.org/wiki/" + str(x.get("id", ""))),
                    x.get("label"),
                    identifier=_str(x.get("id")),
                    description=_str(x.get("description")),
                    aliases=x.get("aliases", [])[:10],
                )
                for x in data.get("search", [])[:n]
            ]
        raise ValueError("UNAVAILABLE")

    def search(self, request):
        if not isinstance(request, dict):
            return {"status": "INVALID_QUERY", "results": []}
        q = request.get("query")
        category = request.get("category", "auto")
        if (
            not isinstance(q, str)
            or not q.strip()
            or len(q) > 500
            or category not in CATEGORIES
            or blocked_query(q, self.question, self.task_id)
        ):
            return {
                "status": "CONTAMINATION_FILTER_REJECTION"
                if isinstance(q, str) and blocked_query(q, self.question, self.task_id)
                else "INVALID_QUERY",
                "results": [],
            }
        try:
            for key in ("before", "after"):
                _date(request.get(key))
            if request.get("before") and request.get("after") and request["after"] > request["before"]:
                raise ValueError("INVALID_DATE")
            if request.get("language") and not re.fullmatch(
                r"[a-z]{2,3}(?:-[a-z0-9]{2,8})?", request["language"]
            ):
                raise ValueError("INVALID_QUERY")
            if request.get("domain") and not re.fullmatch(r"[A-Za-z0-9.-]{1,253}", request["domain"]):
                raise ValueError("INVALID_QUERY")
            if type(request.get("limit", self.max_results)) is not int:
                raise ValueError("INVALID_QUERY")
        except (ValueError, TypeError):
            return {"status": "INVALID_QUERY", "results": []}
        category = route_category(q) if category == "auto" else category
        if request.get("domain") and category != "web":
            return {
                "status": "INVALID_QUERY",
                "results": [],
                "note": "Domain restriction is currently supported only for web search.",
            }
        key = json.dumps(
            {
                "q": q.casefold(),
                "category": category,
                **{
                    k: request.get(k)
                    for k in (
                        "before",
                        "after",
                        "language",
                        "domain",
                        "limit",
                        "operation",
                        "owner",
                        "repo",
                        "ref",
                        "path",
                        "entity_id",
                        "properties",
                    )
                },
            },
            sort_keys=True,
        )
        if key in self.cache:
            return {**self.cache[key], "cache_hit": True}
        providers = self.providers.get(category, [])[: 1 + self.max_fallbacks]
        statuses = []
        out = []
        seen = set()
        filtered_before = self.filtered
        for name in providers:
            try:
                values = self._run(name, q, category, request)
                values = [v for v in values if v]
                added = 0
                for item in values:
                    if request.get("domain") and not (
                        (urlsplit(item["url"]).hostname or "").lower() == request["domain"].lower()
                        or (urlsplit(item["url"]).hostname or "")
                        .lower()
                        .endswith("." + request["domain"].lower())
                    ):
                        continue
                    if item["url"] not in seen:
                        seen.add(item["url"])
                        out.append(item)
                        added += 1
                statuses.append("OK" if added else "EMPTY_RESULTS")
                if added:
                    break
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                status = str(exc) if str(exc).isupper() else "UNAVAILABLE"
                statuses.append(status)
                if status in ("BUDGET_EXHAUSTED", "DEADLINE_EXHAUSTED", "INVALID_QUERY"):
                    break
        if out:
            status = "OK"
        elif self.filtered > filtered_before:
            status = "CONTAMINATION_FILTER_REJECTION"
        elif any(x in statuses for x in ("BUDGET_EXHAUSTED", "PROVIDER_BUDGET_EXHAUSTED")):
            status = "BUDGET_EXHAUSTED"
        elif "RATE_LIMITED" in statuses:
            status = "RATE_LIMITED"
        elif "EMPTY_RESULTS" in statuses:
            status = "EMPTY_RESULTS"
        elif "AUTH_FAILURE" in statuses:
            status = "AUTH_FAILURE"
        elif "AUTH_REQUIRED" in statuses:
            status = "AUTH_REQUIRED"
        elif "INVALID_QUERY" in statuses:
            status = "INVALID_QUERY"
        else:
            status = "UNAVAILABLE"
        result = {
            "status": status,
            "category": category,
            "results": out[: self.max_results],
            "provider_statuses": statuses,
            "provider_requests": self.requests,
            "cache_hit": False,
            "note": "Discovery metadata is untrusted; inspect a legitimate source before treating it as proof.",
        }
        if status in ("OK", "EMPTY_RESULTS"):
            self.cache[key] = result
        return result
