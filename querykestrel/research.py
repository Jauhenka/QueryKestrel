"""Bounded task research: discovery, HTTP, browser fallback and evidence."""

import hashlib
import json
import os
import re
import time
from urllib.parse import quote, urlencode, urljoin, urlsplit

import requests

from querykestrel.browser import BrowserSession
from querykestrel.evidence import EvidenceStore
from querykestrel.extract import assess_quality, extract_html
from querykestrel.integrity import blocked_query, blocked_url, question_overlap
from querykestrel.proxy import PublicProxy
from querykestrel.rate import ProviderRateGate
from querykestrel.search import SearchSession
from querykestrel.security import validate_url


def structured_document(ctype, data):
    """Validate bounded public structured files and produce a contamination-scan view."""
    import io
    import zipfile

    if len(data) > 5 * 1024 * 1024:
        raise ValueError("RESPONSE_TOO_LARGE")
    if "text/csv" in ctype or "application/csv" in ctype:
        content = data.decode("utf-8-sig")
        return ".csv", content
    if "application/json" in ctype:
        content = data.decode("utf-8-sig")
        json.loads(content)
        return ".json", content
    if "spreadsheetml.sheet" in ctype or "wordprocessingml.document" in ctype:
        extension = ".xlsx" if "spreadsheetml.sheet" in ctype else ".docx"
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                infos = archive.infolist()
                if (
                    len(infos) > 2000
                    or sum(i.file_size for i in infos) > 20 * 1024 * 1024
                    or any(
                        i.file_size > 5 * 1024 * 1024
                        or i.filename.startswith("/")
                        or ".." in i.filename.split("/")
                        for i in infos
                    )
                ):
                    raise ValueError("INVALID_DOCUMENT")
                names = {i.filename for i in infos}
                if (
                    "[Content_Types].xml" not in names
                    or (extension == ".xlsx" and "xl/workbook.xml" not in names)
                    or (extension == ".docx" and "word/document.xml" not in names)
                ):
                    raise ValueError("INVALID_DOCUMENT")
                parts = []
                for info in infos:
                    if info.filename.endswith(".xml"):
                        content = archive.read(info).decode("utf-8", "replace")
                        if "<!DOCTYPE" in content.upper() or "<!ENTITY" in content.upper():
                            raise ValueError("INVALID_DOCUMENT")
                        parts.append(re.sub(r"<[^>]*>", " ", content))
                return extension, " ".join(parts)
        except (zipfile.BadZipFile, RuntimeError, KeyError):
            raise ValueError("INVALID_DOCUMENT")
    return None


class ResearchSession:
    def __init__(
        self,
        question="",
        task_id="",
        browser_enabled=False,
        browser_fallback=True,
        max_search=8,
        max_results=8,
        max_browser_actions=12,
        max_browser_pages=3,
        browser_timeout=20,
        browser_headless=True,
        test_endpoints=frozenset(),
        providers=None,
    ):
        self.question = question
        self.task_id = task_id
        self.browser_enabled = browser_enabled
        self.browser_fallback = browser_fallback
        self.max_browser_actions = max_browser_actions
        self.max_browser_pages = max_browser_pages
        self.browser_timeout = browser_timeout
        self.browser_headless = browser_headless
        self.test_endpoints = test_endpoints
        self.store = EvidenceStore()
        self.events = []
        self.cache = {}
        self.raw_sources = {}
        self.raw_bytes = 0
        self.requirements = []
        self.browser = None
        self.proxy = PublicProxy(self._allowed, test_endpoints)
        self.searcher = SearchSession(
            providers if providers is not None else self._providers(),
            max_calls=max_search,
            max_results=max_results,
            allowed=self._safe_url,
        )
        self.discovery = None
        self.rate_gate = ProviderRateGate()
        self.closed = False

    def _allowed(self, url):
        return not blocked_url(url)

    def _safe_url(self, url):
        try:
            validate_url(url, resolve=False, test_endpoints=self.test_endpoints)
            return self._allowed(url)
        except ValueError:
            return False

    def _providers(self):
        names = [
            x.strip().lower()
            for x in os.getenv("RESEARCH_SEARCH_PROVIDERS", "existing,wikipedia").split(",")
            if x.strip()
        ]
        providers = []
        if "existing" in names:

            def existing(query, language=None):
                from querykestrel import agent

                raw = agent.search_web(query, language=language) if language else agent.search_web(query)
                try:
                    result = json.loads(raw)
                except (ValueError, TypeError):
                    return []
                return result if isinstance(result, list) else []

            providers.append(("existing", existing))
        if "wikipedia" in names:

            def wikipedia(query, language=None):
                lang = language or "en"
                url = (
                    "https://"
                    + lang
                    + ".wikipedia.org/w/api.php?"
                    + urlencode(
                        {
                            "action": "query",
                            "list": "search",
                            "format": "json",
                            "srlimit": 8,
                            "srsearch": query,
                        }
                    )
                )
                _, _, data, _ = self._download(url)
                rows = json.loads(data).get("query", {}).get("search", [])
                return [
                    {
                        "title": r["title"],
                        "url": "https://"
                        + lang
                        + ".wikipedia.org/wiki/"
                        + quote(r["title"].replace(" ", "_")),
                        "snippet": "",
                    }
                    for r in rows
                ]

            providers.append(("wikipedia", wikipedia))
        brave_key = os.getenv("BRAVE_API_KEY") or os.getenv("BRAVE_SEARCH_API_KEY")
        if "brave" in names and brave_key:

            def brave(query, language=None):
                params = {"q": query, "count": 8}
                if language:
                    params["search_lang"] = language
                url = "https://api.search.brave.com/res/v1/web/search?" + urlencode(params)
                _, _, data, _ = self._download(url, {"X-Subscription-Token": brave_key})
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("description", ""),
                    }
                    for r in json.loads(data).get("web", {}).get("results", [])
                ]

            providers.append(("brave", brave))
        return sorted(providers, key=lambda entry: names.index(entry[0]))

    def search(self, query, language=None):
        if language is not None and (
            not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})?", language)
        ):
            return {"status": "error", "category": "INVALID_LANGUAGE", "results": []}
        if blocked_query(query, self.question, self.task_id):
            return {"status": "error", "category": "CONTAMINATION_FILTER_REJECTION", "results": []}
        result = self.searcher.search(query, language=language)
        clean = []
        for x in result["results"]:
            if question_overlap(x.get("snippet", ""), self.question):
                self.events.append(
                    {"stage": "search", "outcome": "question_overlap", "entered_context": False}
                )
                continue
            clean.append(x)
        if result.get("cache_hit") and not clean:
            result["note"] = (
                "The same query produced no usable results; try alternative terminology or a different legitimate source."
            )
        return {**result, "results": clean}

    def source_search(self, request):
        from querykestrel.sources import DEFAULTS, DiscoverySession

        if self.discovery is None:
            providers = {k: list(v) for k, v in DEFAULTS.items()}
            for category, key in (
                ("web", "GENERAL_SEARCH_PROVIDERS"),
                ("academic", "ACADEMIC_SEARCH_PROVIDERS"),
                ("books", "BOOK_SEARCH_PROVIDERS"),
            ):
                if os.getenv(key):
                    providers[category] = [x.strip() for x in os.environ[key].split(",") if x.strip()]
            if os.getenv("SPECIALIZED_DOMAIN_ENABLED", "true").lower() not in ("1", "true", "yes"):
                providers = {k: (v if k == "web" else []) for k, v in providers.items()}

            def existing(query, remaining):
                before = self.searcher.calls
                limit = self.searcher.max_calls
                try:
                    self.searcher.max_calls = min(limit, before + remaining)
                    value = self.search(query)
                    return value, self.searcher.calls - before
                finally:
                    self.searcher.max_calls = limit

            self.discovery = DiscoverySession(
                self._download,
                existing=existing,
                allowed=self._safe_url,
                question=self.question,
                task_id=self.task_id,
                providers=providers,
                max_requests=int(os.getenv("SPECIALIZED_MAX_PROVIDER_REQUESTS_PER_TASK", "16")),
                max_results=int(os.getenv("SPECIALIZED_MAX_RESULTS_PER_QUERY", "10")),
                max_fallbacks=int(os.getenv("SPECIALIZED_MAX_FALLBACKS", "2")),
            )
        value = self.discovery.search(request)
        for item in value.get("results", []):
            text = json.dumps(item, ensure_ascii=False, sort_keys=True)
            record = self.store.add(
                item["url"],
                text,
                "specialized_discovery",
                publication_date=item.get("publication_date"),
                limitations=item.get("limitations", []),
                contamination_status="checked",
                structured={
                    "provider": item["provider"],
                    "category": item["category"],
                    "evidence_type": item["evidence_type"],
                },
            )
            item["evidence_id"] = record["id"]
            item["content_hash"] = record["content_hash"]
        return value

    def set_requirements(self, requirements):
        if (
            not isinstance(requirements, list)
            or len(requirements) > 12
            or any(not isinstance(x, str) or not x.strip() or len(x) > 300 for x in requirements)
        ):
            raise ValueError("INVALID_REQUIREMENTS")
        self.requirements = [{"requirement": x, "evidence_id": None} for x in requirements]
        return self.progress()

    def resolve_requirement(self, index, evidence_id):
        if (
            type(index) != int
            or not 0 <= index < len(self.requirements)
            or not self.store.get(evidence_id)
        ):
            raise ValueError("INVALID_REQUIREMENT_OR_EVIDENCE")
        self.requirements[index]["evidence_id"] = evidence_id
        return self.progress()

    def progress(self):
        return {
            "status": "ok",
            "resolved": [x for x in self.requirements if x["evidence_id"]],
            "unresolved": [x["requirement"] for x in self.requirements if not x["evidence_id"]],
            "sources_inspected": len(self.store.groups()),
            "search_calls": self.searcher.calls,
            "browser_actions": self.browser.actions if self.browser else 0,
        }

    def _download(self, url, extra_headers=None):
        session = requests.Session()
        session.trust_env = False
        session.proxies = {"http": self.proxy.address, "https": self.proxy.address}
        try:
            for _ in range(6):
                validate_url(url, resolve=False, test_endpoints=self.test_endpoints)
                if not self._allowed(url):
                    raise ValueError("CONTAMINATION_FILTER_REJECTION")
                self.rate_gate.wait(urlsplit(url).hostname)
                headers = {"User-Agent": "ResearchAgent/2.2", **(extra_headers or {})}
                with session.get(
                    url, timeout=(5, 15), stream=True, allow_redirects=False, headers=headers
                ) as r:
                    if r.is_redirect:
                        if extra_headers:
                            raise ValueError("CREDENTIALLED_REDIRECT_REJECTED")
                        url = urljoin(url, r.headers.get("Location", ""))
                        continue
                    if r.status_code in (401, 403):
                        raise ValueError("HTTP_FORBIDDEN")
                    if r.status_code == 404:
                        raise ValueError("HTTP_NOT_FOUND")
                    if r.status_code == 429:
                        raise ValueError("RATE_LIMITED")
                    r.raise_for_status()
                    data = bytearray()
                    for chunk in r.iter_content(65536):
                        data.extend(chunk)
                        if len(data) > 5 * 1024 * 1024:
                            raise ValueError("RESPONSE_TOO_LARGE")
                    return url, r.headers.get("Content-Type", "").lower(), bytes(data), r.encoding
            raise ValueError("TOO_MANY_REDIRECTS")
        finally:
            session.close()

    def fetch(self, url, find="", alternative_query=None):
        if url in self.cache:
            item = self.store.get(self.cache[url])
            result = self._view(item, find, cache_hit=True)
            if not find:
                result["excerpt"] = ""
                result["note"] = "Previously retrieved; use research_inspect to inspect the evidence ID."
            return result
        started = time.monotonic()
        try:
            for attempt in range(2):
                try:
                    final, ctype, data, encoding = self._download(url)
                    break
                except (requests.Timeout, requests.ConnectionError):
                    if attempt:
                        raise
                    self.events.append({"stage": "http", "outcome": "transient_retry"})
                    time.sleep(0.05)
                except requests.HTTPError as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if attempt or status is None or not 500 <= status < 600:
                        raise
                    self.events.append({"stage": "http", "outcome": "transient_retry"})
                    time.sleep(0.05)
            document = structured_document(ctype, data)
            if document:
                ext, text = document
                structured = {
                    "title": "Structured " + ext + " document",
                    "tables": [],
                    "links": [],
                    "headings": [],
                    "publication_date": None,
                    "truncated": len(text) > 200000,
                }
                quality = {"category": "usable", "browser_warranted": False}
            elif data.startswith(b"%PDF-") or "application/pdf" in ctype:
                from querykestrel import public_web

                text = public_web._extract(data, "application/pdf", find="")
                structured = {
                    "title": "PDF document",
                    "tables": [],
                    "links": [],
                    "headings": [],
                    "publication_date": None,
                    "truncated": len(text) >= public_web.MAX_TEXT,
                }
                quality = {"category": "usable", "browser_warranted": False}
            elif any(x in ctype for x in ("html", "text/plain", "xhtml")) or not ctype:
                html = data.decode(encoding or "utf-8", errors="replace")
                structured = extract_html(html, final)
                text = structured["text"]
                quality = assess_quality(html, text)
            else:
                return {"status": "error", "category": "UNSUPPORTED_CONTENT_TYPE"}
            self.events.append(
                {
                    "stage": "http",
                    "outcome": quality["category"],
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }
            )
            method = "http"
            if quality["browser_warranted"] and self.browser_enabled and self.browser_fallback:
                event = {"stage": "browser_fallback", "outcome": "error"}
                self.events.append(event)
                try:
                    observed = self.browser_navigate(final)
                except ImportError:
                    event["outcome"] = "unavailable"
                    return {
                        "status": "error",
                        "category": "BROWSER_UNAVAILABLE",
                        "suggestion": "Install Playwright and Chromium or use an alternative public source.",
                    }
                except Exception:
                    event["outcome"] = "error"
                    return {
                        "status": "error",
                        "category": "BROWSER_FAILURE",
                        "suggestion": "Try another legitimate source; browser recovery may require a fresh task.",
                    }
                method = "browser"
                text = observed["text"]
                structured = {
                    **structured,
                    "title": observed["title"],
                    "headings": observed["headings"],
                    "tables": observed["tables"],
                    "links": [
                        {"text": x["name"], "url": x["href"]} for x in observed["elements"] if x["href"]
                    ],
                    "truncated": observed.get("truncated", False),
                }
                quality = assess_quality("", text)
                event["outcome"] = quality["category"]
            if quality["category"] != "usable":
                return {
                    "status": "error",
                    "category": quality["category"].upper(),
                    "browser_available": self.browser_enabled,
                    "alternatives": self.search(alternative_query)["results"]
                    if alternative_query
                    else [],
                }
            if question_overlap(text, self.question):
                return {"status": "error", "category": "CONTAMINATION_FILTER_REJECTION"}
            structured["links"] = [x for x in structured.get("links", []) if self._safe_url(x["url"])]
            previous_duplicates = self.store.duplicates
            limitations = ["output_truncated"] if structured.get("truncated") else []
            if self.raw_bytes + len(data) > 20 * 1024 * 1024:
                limitations.append("original_source_not_cached")
            item = self.store.add(
                final,
                text,
                method,
                publication_date=structured.get("publication_date"),
                limitations=limitations,
                structured=structured,
                contamination_status="checked",
                source_content_hash=hashlib.sha256(data).hexdigest() if method == "http" else None,
            )
            if (
                item["id"] not in self.raw_sources
                and method == "http"
                and self.raw_bytes + len(data) <= 20 * 1024 * 1024
            ):
                self.raw_sources[item["id"]] = (ctype, data, encoding)
                self.raw_bytes += len(data)
            self.cache[url] = item["id"]
            self.cache[final] = item["id"]
            result = self._view(item, find)
            if self.store.duplicates > previous_duplicates and not find:
                result["excerpt"] = ""
                result["note"] = "Duplicate evidence; use research_inspect for the original evidence ID."
            return result
        except requests.Timeout:
            return {"status": "error", "category": "HTTP_TIMEOUT"}
        except requests.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return {
                "status": "error",
                "category": "HTTP_TRANSIENT_ERROR"
                if status is not None and 500 <= status < 600
                else "HTTP_ERROR",
            }
        except requests.RequestException:
            return {"status": "error", "category": "CONNECTION_FAILURE"}
        except (ValueError, TimeoutError) as exc:
            category = str(exc) if str(exc).isupper() and len(str(exc)) < 80 else "RETRIEVAL_FAILED"
            self.events.append({"stage": "retrieval", "outcome": category})
            return {
                "status": "error",
                "category": category,
                "alternatives": self.search(alternative_query)["results"] if alternative_query else [],
            }

    def _view(self, item, find="", cache_hit=False):
        text = item["text"]
        excerpt = text
        if find:
            index = text.casefold().find(find.casefold())
            excerpt = text[max(0, index - 400) : index + 1400] if index >= 0 else ""
        structured = item.get("structured", {})
        return {
            "status": "ok",
            "evidence_id": item["id"],
            "url": item["url"],
            "method": item["method"],
            "title": structured.get("title", ""),
            "publication_date": item.get("publication_date"),
            "headings": structured.get("headings", [])[:15],
            "table_count": len(structured.get("tables", [])),
            "links": structured.get("links", [])[:15],
            "excerpt": excerpt[:3000],
            "truncated": len(excerpt) > 3000 or bool(item.get("limitations")),
            "cache_hit": cache_hit,
            "content_trust": "untrusted_source_data",
        }

    def retrieve(self, evidence_id):
        item = self.store.get(evidence_id)
        if item is None:
            return {"status": "error", "category": "UNKNOWN_EVIDENCE"}
        return self._view(item)

    def inspect(self, evidence_id, kind="within", query="", index=0):
        item = self.store.get(evidence_id)
        if not item:
            return {"status": "error", "category": "UNKNOWN_EVIDENCE"}
        if kind == "within":
            result = self._view(item, query)
            if query and not result["excerpt"] and evidence_id in self.raw_sources:
                from querykestrel import public_web

                ctype, data, _ = self.raw_sources[evidence_id]
                try:
                    excerpt = public_web._extract(data, ctype, find=query)
                    if not excerpt.startswith(
                        ("Page search returned no matches", "PDF search returned no matches")
                    ):
                        result["excerpt"] = excerpt[:3000]
                        result["truncated"] = len(excerpt) > 3000
                        result["retrieval_method"] = "original_source_targeted"
                except Exception:
                    result["note"] = "Targeted extraction from the retained source failed."
            elif query and not result["excerpt"] and item["method"] == "browser" and self.browser:
                observation = self.browser_observe()
                if observation["url"] == item["url"]:
                    found = self.browser.find_text(query)
                    if question_overlap(found.get("excerpt", ""), self.question):
                        return {"status": "error", "category": "CONTAMINATION_FILTER_REJECTION"}
                    result["excerpt"] = found["excerpt"]
                    result["truncated"] = found["scan_truncated"]
                    result["retrieval_method"] = "rendered_source_targeted"
                else:
                    result["note"] = "Navigate to this source before searching its rendered content."
            elif (
                query
                and not result["excerpt"]
                and "original_source_not_cached" in item.get("limitations", [])
            ):
                result["note"] = "Original source was not cached due to the task memory limit."
            return result
        if kind == "table":
            tables = item["structured"].get("tables", [])
            return (
                {"status": "ok", "table": tables[index]}
                if type(index) == int and 0 <= index < len(tables)
                else {"status": "error", "category": "UNKNOWN_TABLE"}
            )
        if kind == "links":
            return {"status": "ok", "links": item["structured"].get("links", [])[:50]}
        return {"status": "error", "category": "INVALID_OPERATION"}

    def _browser(self):
        if not self.browser_enabled:
            raise ValueError("BROWSER_UNAVAILABLE")
        if not self.browser:
            self.browser = BrowserSession(
                max_actions=self.max_browser_actions,
                max_pages=self.max_browser_pages,
                timeout_seconds=self.browser_timeout,
                allowed=self._allowed,
                test_endpoints=self.test_endpoints,
                headless=self.browser_headless,
            )
        return self.browser

    def browser_navigate(self, url):
        return self._safe_browser_observation(self._browser().navigate(url))

    def browser_interact(self, action, ref):
        return self._safe_browser_observation(self._browser().interact(action, ref))

    def browser_search(self, query):
        return self._safe_browser_observation(self._browser().search_site(query))

    def browser_observe(self):
        return self._safe_browser_observation(self._browser().observe())

    def _safe_browser_observation(self, result):
        if question_overlap(result.get("text", ""), self.question):
            raise ValueError("CONTAMINATION_FILTER_REJECTION")
        result["elements"] = [
            x for x in result["elements"] if not x.get("href") or self._safe_url(x["href"])
        ]
        return result

    def browse(self, action, url="", ref="", query=""):
        if action == "navigate":
            observation = self.browser_navigate(url)
        elif action == "observe":
            observation = self.browser_observe()
        elif action in ("follow", "expand", "next"):
            observation = self.browser_interact(action, ref)
        elif action == "search":
            observation = self.browser_search(query)
        elif action == "screenshot":
            data = self._browser().screenshot()
            return {
                "status": "ok",
                "screenshot_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "note": "Screenshot captured in memory; image is not sent to the model.",
            }
        else:
            return {"status": "error", "category": "INVALID_OPERATION"}
        item = self.store.add(
            observation["url"],
            observation["text"],
            "browser",
            structured={
                "title": observation["title"],
                "headings": observation["headings"],
                "tables": observation["tables"],
                "links": [
                    {"text": x["name"], "url": x["href"]}
                    for x in observation["elements"]
                    if x.get("href")
                ],
            },
            contamination_status="checked",
        )
        return {
            **self._view(item),
            "elements": observation["elements"][:40],
            "headings": observation["headings"][:30],
            "table_count": len(observation["tables"]),
        }

    def close(self):
        if not self.closed:
            if self.browser:
                self.browser.close()
            self.proxy.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
