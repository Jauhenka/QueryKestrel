"""Small provider-independent per-task search with bounded fallback."""

import time
from urllib.parse import urlsplit, urlunsplit

import requests


class SearchSession:
    def __init__(self, providers, max_calls=8, max_results=8, allowed=lambda url: True):
        self.providers = providers
        self.max_calls = max_calls
        self.max_results = max_results
        self.allowed = allowed
        self.calls = 0
        self.cache = {}
        self.events = []

    def search(self, query, language=None):
        normalized = " ".join(str(query).split())
        if not normalized or len(normalized) > 500:
            return {"status": "error", "category": "INVALID_QUERY", "results": []}
        key = (normalized.casefold(), language)
        if key in self.cache:
            return {**self.cache[key], "cache_hit": True}
        results = []
        seen = set()
        for name, provider in self.providers:
            for attempt in range(2):
                if self.calls >= self.max_calls:
                    break
                self.calls += 1
                started = time.monotonic()
                try:
                    for x in (
                        provider(normalized, language=language) if language else provider(normalized)
                    ) or []:
                        url = x.get("url") or x.get("href")
                        p = urlsplit(str(url or ""))
                        if p.scheme not in ("http", "https") or not p.hostname or not self.allowed(url):
                            continue
                        canonical = urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path, p.query, ""))
                        if canonical not in seen:
                            seen.add(canonical)
                            results.append(
                                {
                                    "title": str(x.get("title", ""))[:300],
                                    "url": url,
                                    "href": url,
                                    "snippet": str(x.get("snippet") or x.get("body") or "")[:500],
                                    "provider": name,
                                }
                            )
                            if len(results) >= self.max_results:
                                break
                    self.events.append(
                        {
                            "provider": name,
                            "outcome": "success" if results else "empty",
                            "duration_ms": round((time.monotonic() - started) * 1000),
                        }
                    )
                    break
                except (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError):
                    self.events.append(
                        {
                            "provider": name,
                            "outcome": "transient_error",
                            "duration_ms": round((time.monotonic() - started) * 1000),
                        }
                    )
                except Exception:
                    self.events.append(
                        {
                            "provider": name,
                            "outcome": "error",
                            "duration_ms": round((time.monotonic() - started) * 1000),
                        }
                    )
                    break
            if results:
                break
        result = {
            "status": "ok" if results else "unavailable",
            "results": results,
            "provider_calls": self.calls,
            "cache_hit": False,
        }
        self.cache[key] = result
        return result
