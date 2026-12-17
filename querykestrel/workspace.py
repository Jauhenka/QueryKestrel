"""Task-scoped in-memory artifact registry; no model-provided host paths."""

import csv
import hashlib
import io
import json
import secrets
from pathlib import PurePosixPath

ALLOWED = {
    ".txt",
    ".csv",
    ".tsv",
    ".json",
    ".xlsx",
    ".xlsm",
    ".pdf",
    ".docx",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
    ".zip",
    ".html",
    ".xml",
    ".pdb",
    ".py",
}


def validate_name(name):
    if (
        not isinstance(name, str)
        or not 1 <= len(name) <= 128
        or not name.isprintable()
        or any(x in name for x in ("/", "\\", ":", "\x00"))
        or name in (".", "..")
        or name.startswith(".")
    ):
        raise ValueError("INVALID_ARTIFACT_NAME")
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in ALLOWED:
        raise ValueError("UNSUPPORTED_ARTIFACT_TYPE")
    return suffix


def validate_bytes(name, data):
    suffix = validate_name(name)
    if not isinstance(data, bytes):
        raise ValueError("INVALID_ARTIFACT_DATA")
    signatures = {
        ".pdf": b"%PDF-",
        ".png": b"\x89PNG\r\n\x1a\n",
        ".jpg": b"\xff\xd8\xff",
        ".jpeg": b"\xff\xd8\xff",
        ".xlsx": b"PK\x03\x04",
        ".xlsm": b"PK\x03\x04",
        ".docx": b"PK\x03\x04",
        ".pptx": b"PK\x03\x04",
        ".zip": b"PK\x03\x04",
    }
    if suffix in signatures and not data.startswith(signatures[suffix]):
        raise ValueError("ARTIFACT_SIGNATURE_MISMATCH")
    if suffix in (".txt", ".csv", ".tsv", ".json", ".html", ".xml", ".pdb", ".py"):
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("INVALID_TEXT_ENCODING")
    return suffix


class ArtifactStore:
    def __init__(
        self, max_artifact_bytes=5 * 1024 * 1024, max_workspace_bytes=20 * 1024 * 1024, max_artifacts=40
    ):
        self.max_artifact_bytes = max_artifact_bytes
        self.max_workspace_bytes = max_workspace_bytes
        self.max_artifacts = max_artifacts
        self.items = {}
        self.closed = False

    def stage(self, name, data, origin, provenance=None):
        if self.closed:
            raise ValueError("WORKSPACE_CLOSED")
        suffix = validate_bytes(name, data)
        if len(data) > self.max_artifact_bytes:
            raise ValueError("ARTIFACT_TOO_LARGE")
        digest = hashlib.sha256(data).hexdigest()
        for item in self.items.values():
            if item["sha256"] == digest and item["type"] == suffix:
                return self._meta(item)
        if (
            len(self.items) >= self.max_artifacts
            or sum(len(i["_data"]) for i in self.items.values()) + len(data) > self.max_workspace_bytes
        ):
            raise ValueError("WORKSPACE_LIMIT")
        item = {
            "id": "A" + secrets.token_hex(10),
            "filename": name,
            "type": suffix,
            "size": len(data),
            "origin": str(origin)[:40],
            "sha256": digest,
            "provenance": provenance or {},
            "_data": data,
        }
        self.items[item["id"]] = item
        return self._meta(item)

    def _meta(self, item):
        return {k: v for k, v in item.items() if k != "_data"}

    def list(self):
        return [self._meta(i) for i in self.items.values()]

    def get_bytes(self, artifact_id):
        if self.closed or artifact_id not in self.items:
            raise ValueError("INVALID_INPUT_REFERENCE")
        return self.items[artifact_id]["_data"]

    def inspect(self, artifact_id, limit=3000):
        if type(limit) != int or not 1 <= limit <= 10000:
            raise ValueError("INVALID_INSPECTION_LIMIT")
        data = self.get_bytes(artifact_id)
        item = self.items[artifact_id]
        result = {"artifact": self._meta(item)}
        if item["type"] in (".txt", ".csv", ".tsv", ".json", ".html", ".xml", ".pdb", ".py"):
            text = data.decode("utf-8-sig")
            result.update(text=text[:limit], truncated=len(text) > limit)
            if item["type"] == ".json" and len(text) <= limit:
                try:
                    result["json"] = json.loads(text)
                except ValueError:
                    result["error"] = "INVALID_JSON"
            if item["type"] in (".csv", ".tsv"):
                try:
                    result["rows"] = [
                        row[:30]
                        for row in list(
                            csv.reader(
                                io.StringIO(text[:limit]),
                                delimiter="\t" if item["type"] == ".tsv" else ",",
                            )
                        )[:30]
                    ]
                except csv.Error:
                    result["error"] = "INVALID_CSV"
        elif item["type"] in (".png", ".jpg", ".jpeg"):
            from PIL import Image

            with Image.open(io.BytesIO(data)) as image:
                result.update(width=image.width, height=image.height, format=image.format)
        else:
            result["note"] = "Use the existing document tools or stage the artifact for computation."
        return result

    def close(self):
        self.items.clear()
        self.closed = True
