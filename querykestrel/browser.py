"""Task-local read-only Playwright browser, isolated from user profiles."""

import os
import queue
import re
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from urllib.parse import urlencode, urlsplit

from querykestrel.proxy import PublicProxy
from querykestrel.security import validate_url

_OBSERVE = """() => {
 const visible = e => !!(e.getClientRects().length) && getComputedStyle(e).visibility !== 'hidden';
 const all = Array.from(document.querySelectorAll('a,summary,button,input,select,[role=button],[role=link]')).filter(visible).slice(0,100);
 return {title:document.title, url:location.href, text:(document.body?.innerText||'').slice(0,100000),
  elements:all.map((e,i)=>({ref:'e'+i,tag:e.tagName.toLowerCase(),role:e.getAttribute('role')||({A:'link',BUTTON:'button',SUMMARY:'button',INPUT:'textbox',SELECT:'combobox'}[e.tagName]||''),
   name:(e.getAttribute('aria-label')||e.innerText||e.getAttribute('placeholder')||'').trim().slice(0,200),
   href:e.href||'',type:e.getAttribute('type')||'',expanded:e.getAttribute('aria-expanded')})),
  headings:Array.from(document.querySelectorAll('h1,h2,h3,h4,h5,h6')).filter(visible).slice(0,100).map(e=>({level:Number(e.tagName[1]),text:e.innerText.slice(0,300)})),
  tables:Array.from(document.querySelectorAll('table')).slice(0,20).map((t,i)=>{const rows=Array.from(t.rows).filter(r=>!r.closest('tfoot')); return {index:i,caption:(t.caption?.innerText||'').slice(0,200),columns:rows.length?Array.from(rows[0].cells).slice(0,30).map(c=>c.innerText.slice(0,300)):[],rows:rows.slice(1,101).map(r=>Array.from(r.cells).slice(0,30).map(c=>c.innerText.slice(0,300))),footnotes:Array.from(t.querySelectorAll('tfoot tr')).slice(0,20).map(r=>r.innerText.slice(0,500)),truncated:rows.length>101};})};
}"""


class _DaemonExecutor:
    def __init__(self):
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True, name="querykestrel-browser")
        self.thread.start()

    def _run(self):
        while True:
            job = self.queue.get()
            if job is None:
                return
            future, fn, args = job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)

    def submit(self, fn, *args):
        future = Future()
        self.queue.put((future, fn, args))
        return future

    def shutdown(self, **kwargs):
        self.queue.put(None)


class BrowserSession:
    def __init__(
        self,
        max_actions=12,
        max_pages=3,
        timeout_seconds=20,
        allowed=lambda url: True,
        test_endpoints=frozenset(),
        headless=True,
    ):
        if not 1 <= max_actions <= 50 or not 1 <= max_pages <= 5 or not 1 <= timeout_seconds <= 60:
            raise ValueError("Invalid browser limits")
        self.max_actions = max_actions
        self.max_pages = max_pages
        self.timeout = timeout_seconds
        self.allowed = allowed
        self.test_endpoints = test_endpoints
        self.headless = headless
        self.actions = 0
        self.executor = _DaemonExecutor()
        self.proxy = None
        self.context = None
        self.page = None
        self.playwright = None
        self.browser = None
        self._lock = threading.Lock()
        self._closed = False

    def _call(self, fn, *args):
        if self._closed:
            raise ValueError("BROWSER_CLOSED")
        future = self.executor.submit(fn, *args)
        try:
            return future.result(timeout=self.timeout + 5)
        except FutureTimeout:
            raise TimeoutError("BROWSER_TIMEOUT")

    def _start(self):
        if self.browser:
            if self.browser.is_connected() and self.page and not self.page.is_closed():
                return
            for obj in (self.context, self.browser, self.playwright):
                if obj:
                    try:
                        obj.close() if obj is not self.playwright else obj.stop()
                    except Exception:
                        pass
            if self.proxy:
                self.proxy.close()
            self.proxy = None
            self.context = None
            self.page = None
            self.playwright = None
            self.browser = None
        from playwright.sync_api import sync_playwright

        self.proxy = PublicProxy(self.allowed, self.test_endpoints)
        self.playwright = sync_playwright().start()
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in (
                "SYSTEMROOT",
                "WINDIR",
                "PATH",
                "PATHEXT",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "HOME",
                "LANG",
                "PLAYWRIGHT_BROWSERS_PATH",
            )
        }
        self.browser = self.playwright.chromium.launch(
            headless=self.headless,
            proxy={"server": self.proxy.address, "bypass": "<-loopback>"},
            env=env,
            args=[
                "--disable-quic",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--disable-background-networking",
            ],
        )
        self.context = self.browser.new_context(
            service_workers="block",
            accept_downloads=False,
            permissions=[],
            viewport={"width": 1024, "height": 768},
        )
        self.context.set_default_timeout(self.timeout * 1000)
        self.context.set_default_navigation_timeout(self.timeout * 1000)

        def route(r):
            req = r.request
            try:
                if req.method not in ("GET", "HEAD") or not self.allowed(req.url):
                    raise ValueError("BLOCKED")
                validate_url(req.url, resolve=False, test_endpoints=self.test_endpoints)
                r.continue_()
            except Exception:
                r.abort("blockedbyclient")

        self.context.route("**/*", route)
        if hasattr(self.context, "route_web_socket"):
            self.context.route_web_socket("**/*", lambda ws: ws.close())
        self.context.on(
            "page", lambda page: page.close() if len(self.context.pages) > self.max_pages else None
        )
        self.page = self.context.new_page()

    def _spend(self):
        if self.actions >= self.max_actions:
            raise ValueError("BROWSER_ACTION_BUDGET_EXHAUSTED")
        self.actions += 1

    def _check(self, url):
        validate_url(url, resolve=False, test_endpoints=self.test_endpoints)
        if not self.allowed(url):
            raise ValueError("CONTAMINATION_FILTER_REJECTION")

    def navigate(self, url):
        self._check(url)
        return self._call(self._navigate, url)

    def _navigate(self, url):
        self._spend()
        self._start()
        self.page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
        self.page.wait_for_timeout(min(700, self.timeout * 1000 // 3))
        self._check(self.page.url)
        return self._observe()

    def observe(self):
        return self._call(self._observe)

    def _observe(self):
        if not self.page:
            raise ValueError("NO_BROWSER_PAGE")
        result = self.page.evaluate(_OBSERVE)
        self._check(result["url"])
        result["actions_used"] = self.actions
        result["truncated"] = len(result["text"]) >= 100000
        self._elements = result["elements"]
        return result

    def interact(self, action, ref):
        if action not in ("follow", "expand", "next"):
            raise ValueError("UNSUPPORTED_ACTION")
        if not re.fullmatch(r"e\d{1,3}", str(ref)):
            raise ValueError("INVALID_ELEMENT")
        return self._call(self._interact, action, ref)

    def _interact(self, action, ref):
        self._spend()
        info = next((x for x in getattr(self, "_elements", []) if x["ref"] == ref), None)
        if not info:
            raise ValueError("STALE_ELEMENT")
        if action in ("follow", "next"):
            if not info["href"]:
                raise ValueError("NOT_A_LINK")
            self._check(info["href"])
            self.page.goto(info["href"], wait_until="domcontentloaded", timeout=self.timeout * 1000)
        else:
            if info["tag"] != "summary":
                raise ValueError("UNSAFE_INTERACTION")
            idx = int(ref[1:])
            locator = (
                self.page.locator("a,summary,button,input,select,[role=button],[role=link]")
                .filter(visible=True)
                .nth(idx)
            )
            locator.click(timeout=self.timeout * 1000)
        return self._observe()

    def search_site(self, query):
        if not isinstance(query, str) or not 1 <= len(query) <= 200:
            raise ValueError("INVALID_QUERY")
        return self._call(self._search_site, query)

    def _search_site(self, query):
        self._spend()
        form = (
            self.page.locator("form[method=get],form:not([method])")
            .filter(has=self.page.locator("input[type=search],input[type=text],input:not([type])"))
            .first
        )
        if not form.count():
            raise ValueError("NO_READ_ONLY_SEARCH")
        info = form.evaluate(
            "e => ({action:e.action, method:(e.method||'get').toLowerCase(), name:(e.querySelector('input[type=search],input[type=text],input:not([type])')||{}).name})"
        )
        if (
            info["method"] != "get"
            or not info["name"]
            or urlsplit(info["action"]).netloc != urlsplit(self.page.url).netloc
        ):
            raise ValueError("UNSAFE_SEARCH")
        url = info["action"] + ("&" if "?" in info["action"] else "?") + urlencode({info["name"]: query})
        self._check(url)
        self.page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
        return self._observe()

    def find_text(self, query):
        if not isinstance(query, str) or not 1 <= len(query) <= 200:
            raise ValueError("INVALID_QUERY")
        return self._call(self._find_text, query)

    def _find_text(self, query):
        self._spend()
        return self.page.evaluate(
            "q => {const raw=document.body?.innerText||''; const t=raw.slice(0,2000000); const i=t.toLowerCase().indexOf(q.toLowerCase()); return {found:i>=0,excerpt:i<0?'':t.slice(Math.max(0,i-400),i+1400),scan_truncated:raw.length>t.length};}",
            query,
        )

    def screenshot(self):
        return self._call(self._screenshot)

    def _screenshot(self):
        self._spend()
        data = self.page.screenshot(type="png", full_page=False, timeout=self.timeout * 1000)
        if len(data) > 2 * 1024 * 1024:
            raise ValueError("SCREENSHOT_LIMIT")
        return data

    def close(self):
        if self._closed:
            return

        def cleanup():
            for obj in (self.context, self.browser, self.playwright):
                if obj:
                    try:
                        obj.close() if obj is not self.playwright else obj.stop()
                    except Exception:
                        pass
            if self.proxy:
                self.proxy.close()

        try:
            try:
                self.executor.submit(cleanup).result(timeout=2)
            except FutureTimeout:
                pass
        finally:
            self._closed = True
            self.executor.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
