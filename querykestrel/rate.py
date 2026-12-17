"""Cross-process, conservative minimum spacing for known public provider APIs."""

import json
import os
import threading
import time
from pathlib import Path

_GUARD = threading.Lock()
INTERVALS = {
    "api.search.brave.com": 1.1,
    "api.crossref.org": 1.1,
    "api.openalex.org": 1.1,
    "web.archive.org": 1.1,
    "api.github.com": 1.1,
    "openlibrary.org": 1.1,
    "www.wikidata.org": 1.1,
}


class ProviderRateGate:
    def __init__(self, root=Path("runs/querykestrel/provider_rate"), clock=time.time, sleep=time.sleep):
        self.root = Path(root)
        self.clock = clock
        self.sleep = sleep

    def wait(self, host):
        interval = INTERVALS.get(str(host or "").lower())
        if interval is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / "provider.lock"
        state = self.root / "timestamps.json"
        with _GUARD, lock.open("a+b") as stream:
            stream.seek(0)
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                data = json.loads(state.read_text(encoding="utf8")) if state.exists() else {}
                last = float(data.get(host, 0))
                delay = max(0, min(interval, last + interval - self.clock()))
                if delay:
                    self.sleep(delay)
                data[host] = self.clock()
                state.write_text(json.dumps(data), encoding="utf8")
            finally:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_UN)
