"""Fetch and verify the pinned upstream chess model weights on first use."""

import hashlib
import io
import os
import threading
import time
import zipfile
from pathlib import Path

import requests

ARCHIVE_URL = "https://github.com/tsoj/Chess_diagram_to_FEN/releases/download/1.0/models.zip"
ARCHIVE_SIZE = 864303535
MODELS = {
    "best_model_existence_0.999_2026-03-09-00-23-33.pth": "7dbcaa4203874b0ad821b1144855c2466fb22a97b3209b55db2ae8c4a2a89ac9",
    "best_model_image_rotation_0.995_2026-03-09-02-01-21.pth": "7c1c976e79f78ce20b9528c1ea2f4b575402efb265fd6b5441202d30bfb990e8",
    "best_model_orientation_0.988_2026-03-03-02-34-18.pth": "0cc1197e2567affc4696dba1897ce725cc57f339959dbaf5901e60ab1ed6be07",
    "best_model_position_0.977_2026-03-09-00-47-01.pth": "35b58ecbc72b546b980730b6127bdf6903d2109aa3f8a40ed8a800ea609f711d",
    "best_model_quad_0.971_2026-03-09-22-01-38.pth": "a46a1164d7574ecf13e936aff75f0a3bc7800e81b855fbf09e22494aa1814114",
}
_lock = threading.Lock()


def model_dir():
    return Path(os.getenv("CHESS_RECOGNITION_MODEL_DIR", "runs/chess_recognition_models")).resolve()


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _RemoteArchive(io.RawIOBase):
    def __init__(self, deadline):
        self.pos = 0
        self.deadline = deadline
        self.session = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else ARCHIVE_SIZE + offset
        return self.pos

    def read(self, n=-1):
        if self.pos >= ARCHIVE_SIZE or n == 0:
            return b""
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Chess model download timed out")
        end = ARCHIVE_SIZE - 1 if n < 0 else min(ARCHIVE_SIZE - 1, self.pos + n - 1)
        response = self.session.get(
            ARCHIVE_URL,
            headers={"Range": f"bytes={self.pos}-{end}", "Accept-Encoding": "identity"},
            timeout=(min(10, remaining), min(60, remaining)),
        )
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != end - self.pos + 1:
            raise ValueError("Invalid archive range response")
        self.pos += len(response.content)
        return response.content


def ensure_chess_models(timeout=300):
    """Return the model directory after verifying every file; never extract archive paths."""
    deadline = time.monotonic() + timeout
    if timeout <= 0 or not _lock.acquire(timeout=timeout):
        raise TimeoutError("Chess models are still downloading")
    try:
        directory = model_dir()
        directory.mkdir(parents=True, exist_ok=True)
        missing = [
            name
            for name, expected in MODELS.items()
            if not (directory / name).is_file() or _digest(directory / name) != expected
        ]
        if missing:
            with zipfile.ZipFile(_RemoteArchive(deadline)) as archive:
                for name in missing:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Chess model download timed out")
                    data = archive.read("models/chess/" + name)
                    if hashlib.sha256(data).hexdigest() != MODELS[name]:
                        raise ValueError("Chess model checksum mismatch")
                    temporary = directory / (name + ".part")
                    try:
                        temporary.write_bytes(data)
                        temporary.replace(directory / name)
                    finally:
                        temporary.unlink(missing_ok=True)
        return directory
    finally:
        _lock.release()
