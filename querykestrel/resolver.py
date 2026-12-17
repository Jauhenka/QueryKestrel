"""Read a single local attachment into a bounded, validated snapshot."""

import hashlib
import io
import json
import mimetypes
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MAX_BYTES = 10 * 1024 * 1024
EXTENSIONS = {
    ".txt",
    ".csv",
    ".json",
    ".py",
    ".pdf",
    ".xlsx",
    ".xlsm",
    ".docx",
    ".pptx",
    ".zip",
    ".pdb",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".mp3",
    ".wav",
    ".ogg",
    ".flac",
    ".m4a",
    ".mp4",
}


def validate_filename(name):
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 200
        or name in (".", "..")
        or name.startswith(".")
    ):
        return False
    if any(c in name for c in "/\\:") or any(ord(c) < 32 or ord(c) == 127 for c in name):
        return False
    if name[-1] in (" ", ".") or Path(name).suffix.lower() not in EXTENSIONS:
        return False
    if re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", name, re.I):
        return False
    return True


def validate_attachment(name, data):
    """Return a concise validation error, or None; never execute input."""
    if not validate_filename(name):
        return "Invalid filename or unsupported extension."
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        return "Invalid attachment size."
    ext = Path(name).suffix.lower()
    try:
        if ext in (".txt", ".csv", ".json", ".py"):
            if b"\x00" in data:
                return "Text attachment contains NUL bytes."
            text = data.decode("utf-8-sig")
            if ext == ".json":
                json.loads(text)
        elif ext == ".pdb":
            from querykestrel.attachments import is_text_pdb

            if not is_text_pdb(data):
                return "Unsupported or invalid PDB structure."
        elif ext == ".pdf":
            if not data.startswith(b"%PDF-"):
                return "Not a PDF."
            from pypdf import PdfReader

            if not PdfReader(io.BytesIO(data)).pages:
                return "Empty PDF."
        elif ext in (".xlsx", ".xlsm", ".docx", ".pptx", ".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                members = z.infolist()
                if len(members) > 10000 or sum(m.file_size for m in members) > 100 * 1024 * 1024:
                    return "Archive exceeds limits."
                for m in members:
                    p = PurePosixPath(m.filename.replace("\\", "/"))
                    if p.is_absolute() or ".." in p.parts or ":" in m.filename:
                        return "Unsafe archive member."
                    if m.file_size > 0 and (m.compress_size == 0 or m.file_size / m.compress_size > 200):
                        return "Archive compression ratio exceeds limit."
                names = set(z.namelist())
                required = {
                    ".xlsx": "xl/workbook.xml",
                    ".xlsm": "xl/workbook.xml",
                    ".docx": "word/document.xml",
                    ".pptx": "ppt/presentation.xml",
                }
                if ext in required and required[ext] not in names:
                    return "Unexpected Office document contents."
            if ext in (".xlsx", ".xlsm"):
                from openpyxl import load_workbook

                book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
                try:
                    if not book.sheetnames:
                        return "Workbook has no worksheets."
                finally:
                    book.close()
        elif ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
            from PIL import Image

            with Image.open(io.BytesIO(data)) as image:
                expected = {
                    ".png": "PNG",
                    ".jpg": "JPEG",
                    ".jpeg": "JPEG",
                    ".gif": "GIF",
                    ".webp": "WEBP",
                    ".bmp": "BMP",
                }
                if image.format != expected[ext] or image.width * image.height > 12000000:
                    return "Unexpected or oversized image."
                image.verify()
        elif ext == ".mp3":
            if not (
                data.startswith(b"ID3") or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)
            ):
                return "Not an MP3."
        elif ext == ".wav":
            if not (data.startswith(b"RIFF") and data[8:12] == b"WAVE"):
                return "Not a WAV file."
        elif ext == ".ogg":
            if not data.startswith(b"OggS"):
                return "Not an Ogg file."
        elif ext == ".flac":
            if not data.startswith(b"fLaC"):
                return "Not a FLAC file."
        elif ext in (".m4a", ".mp4"):
            if data[4:8] != b"ftyp":
                return "Not an MP4 container."
    except Exception:
        return "Attachment content could not be validated."
    return None


@dataclass(frozen=True)
class Attachment:
    """Both passes use the same bytes, even if the original file changes."""

    original_filename: str
    _data: bytes = field(repr=False)

    def __post_init__(self):
        error = validate_attachment(self.original_filename, self._data)
        if error:
            raise ValueError(error)

    @classmethod
    def load(cls, filename):
        path = Path(filename)
        if path.is_symlink() or not path.is_file() or not validate_filename(path.name):
            raise ValueError("Expected a supported local file, not a link or directory.")
        with path.open("rb") as stream:
            return cls(path.name, stream.read(MAX_BYTES + 1))

    @property
    def media_type(self):
        return mimetypes.guess_type(self.original_filename)[0] or "application/octet-stream"

    @property
    def size(self):
        return len(self._data)

    @property
    def sha256(self):
        return hashlib.sha256(self._data).hexdigest()

    @property
    def provenance(self):
        return {"source": "local", "resolution_status": "resolved"}

    def read_authorized(self):
        return self._data


class AttachmentResolver:
    def __init__(self, attachment):
        self.attachment = attachment
        self.filename = attachment.original_filename if attachment else ""
        self.diagnostics = {
            "attachment_filename": self.filename,
            "attachment_source": "local" if attachment else None,
            "attachment_resolution_status": "resolved" if attachment else "not_applicable",
            "attachment_size_bytes": attachment.size if attachment else None,
            "attachment_processing_status": "not_attempted",
            "attachment_error_category": None,
        }

    def resolve(self):
        if not self.attachment:
            raise ValueError("ATTACHMENT_UNAVAILABLE")
        return self.attachment
