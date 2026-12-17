"""Bounded attachment inspection; archive entries are never extracted to disk."""

import io
import json
import os
import zipfile
from pathlib import PurePosixPath

MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 12000


def inspect_attachment(name, data):
    if len(data) > MAX_BYTES:
        return "Attachment exceeds size limit."
    suffix = PurePosixPath(name.lower()).suffix
    try:
        if suffix in (".txt", ".csv", ".json", ".py"):
            return data.decode("utf-8-sig", errors="replace")[:MAX_TEXT]
        if suffix == ".pdf":
            from pypdf import PdfReader

            pdf = PdfReader(io.BytesIO(data))
            return (
                "Pages: %d\n" % len(pdf.pages)
                + "\n".join((p.extract_text() or "") for p in pdf.pages[:50])
            )[:MAX_TEXT]
        if suffix in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook

            book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            parts = []
            try:
                for sheet in book:
                    parts.append(
                        f"Sheet: {sheet.title}; dimensions: {sheet.max_row if sheet.max_row is not None else 'unknown'} rows x {sheet.max_column if sheet.max_column is not None else 'unknown'} columns"
                    )
                    rows = sheet.iter_rows(
                        max_row=min(sheet.max_row, 100) if sheet.max_row is not None else 100,
                        max_col=min(sheet.max_column, 50) if sheet.max_column is not None else 50,
                        values_only=True,
                    )
                    headers = next(rows, ())
                    observed = [set() for _ in headers]
                    preview = []
                    for row in rows:
                        for i, value in enumerate(row):
                            if value is not None:
                                observed[i].add(type(value).__name__)
                        preview.append("\t".join("" if value is None else str(value) for value in row))
                        if sum(map(len, preview)) > MAX_TEXT:
                            break
                    if headers:
                        parts.append(
                            "Columns (first row; observed types): "
                            + ", ".join(
                                f"{name}: {'/'.join(sorted(observed[i])) or 'unknown'}"
                                for i, name in enumerate(headers)
                                if name is not None
                            )
                        )
                        parts.append("\t".join("" if value is None else str(value) for value in headers))
                    parts.extend(preview)
            finally:
                book.close()
            return "\n".join(parts)[:MAX_TEXT]
        if suffix == ".docx":
            from docx import Document

            doc = Document(io.BytesIO(data))
            return (
                "\n".join(p.text for p in doc.paragraphs)
                + "\n"
                + "\n".join(
                    "\t".join(c.text for c in row.cells) for table in doc.tables for row in table.rows
                )
            )[:MAX_TEXT]
        if suffix == ".pptx":
            from pptx import Presentation

            deck = Presentation(io.BytesIO(data))
            return "\n".join(
                f"Slide {i}: " + " ".join(shape.text for shape in slide.shapes if shape.has_text_frame)
                for i, slide in enumerate(deck.slides, 1)
            )[:MAX_TEXT]
        if suffix == ".pdb":
            from querykestrel.attachments import inspect_pdb

            return inspect_pdb(data)
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 100 or sum(e.file_size for e in entries) > MAX_BYTES:
                    return "Archive exceeds resource limits."
                for e in entries:
                    p = PurePosixPath(e.filename.replace("\\", "/"))
                    if (
                        p.is_absolute()
                        or ".." in p.parts
                        or ":" in e.filename
                        or (e.external_attr >> 16) & 0o170000 == 0o120000
                    ):
                        return "Unsafe archive entry rejected."
                    if e.file_size > 0 and (e.compress_size == 0 or e.file_size / e.compress_size > 100):
                        return "Archive exceeds compression ratio limit."
                return "\n".join(f"{e.filename} ({e.file_size} bytes)" for e in entries)[:MAX_TEXT]
        if suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:
                return f"Image: {im.format}, {im.width} x {im.height}, mode {im.mode}"
        return f"Unsupported attachment type: {suffix or 'unknown'}"
    except Exception as exc:
        return "Attachment inspection failed: " + type(exc).__name__


def render_pdf_page(data, page):
    try:
        import pymupdf

        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            page = int(page)
            if page < 1 or page > len(doc):
                return "PDF page out of range."
            pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
            if pix.width * pix.height > 12000000:
                return "PDF page exceeds image size limit."
            return pix.tobytes("png")
        finally:
            doc.close()
    except Exception as exc:
        return "PDF rendering failed: " + type(exc).__name__


def provider_failure(kind, exc):
    """Report provider error type and status without exception bodies or credentials."""
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    suffix = f" HTTP {status}" if type(status) is int and 100 <= status <= 599 else ""
    return f"{kind} unavailable: {type(exc).__name__}{suffix}"


def analyze_image(name, data, prompt, timeout=60, region=None):
    import base64
    from urllib.parse import urlsplit

    from PIL import Image

    model = os.getenv("VISION_MODEL")
    key = os.getenv("VISION_API_KEY") or os.getenv("LLM_API_KEY")
    base = os.getenv("VISION_BASE_URL") or os.getenv("LLM_BASE_URL")
    if not all((model, key, base)):
        return "Vision model is not configured."
    try:
        from openai import OpenAI

        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > 12000000:
                return "Image exceeds pixel limit."
            if region:
                try:
                    coords = [float(x.strip()) for x in region.split(",")]
                    if len(coords) != 4 or not (
                        0 <= coords[0] < coords[2] <= 1 and 0 <= coords[1] < coords[3] <= 1
                    ):
                        raise ValueError()
                    box = (
                        int(coords[0] * im.width),
                        int(coords[1] * im.height),
                        int(coords[2] * im.width),
                        int(coords[3] * im.height),
                    )
                    if box[0] >= box[2] or box[1] >= box[3]:
                        raise ValueError()
                    im = im.crop(box)
                except (ValueError, TypeError, AttributeError):
                    return "Vision unavailable: invalid image region."
            im.thumbnail((2048, 2048))
            output = io.BytesIO()
            im.convert("RGB").save(output, format="JPEG", quality=85)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        client = OpenAI(api_key=key, base_url=base, timeout=timeout, max_retries=0)
        extra = {}
        if urlsplit(base).hostname == "api.deepseek.com" and model in (
            "deepseek-flash",
            "deepseek-v4-flash-vision-exp",
        ):
            extra["extra_body"] = {"thinking": {"type": "disabled"}}
        from querykestrel.usage import current

        tracker = current()
        usage_index = tracker.vision_attempt() if tracker else None
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt[:1000] or "Describe this image and transcribe visible text.",
                        },
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
                    ],
                }
            ],
            max_tokens=1200,
            **extra,
        )
        if tracker:
            tracker.vision_result(usage_index, getattr(response, "usage", None))
        choice = response.choices[0]
        content = (choice.message.content or "")[:6000]
        if content.strip():
            return content
        reason = getattr(choice, "finish_reason", None)
        if reason not in ("stop", "length", "content_filter", "tool_calls", "function_call"):
            reason = "unknown"
        return f"Vision model returned no text. finish_reason={reason}"
    except Exception as exc:
        return provider_failure("Vision", exc)


def transcribe_audio(name, data, timeout=60):
    provider = os.getenv("TRANSCRIPTION_PROVIDER", "openai").strip().lower() or "openai"
    if provider == "deepseek":
        return transcribe_deepseek(data, timeout)
    if provider != "openai":
        return "Transcription unavailable: unsupported provider."
    model = os.getenv("TRANSCRIPTION_MODEL")
    key = os.getenv("TRANSCRIPTION_API_KEY") or os.getenv("LLM_API_KEY")
    base = os.getenv("TRANSCRIPTION_BASE_URL") or os.getenv("LLM_BASE_URL")
    if not all((model, key, base)):
        return "Transcription model is not configured."
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=base, timeout=timeout, max_retries=0)
        from querykestrel.usage import current

        tracker = current()
        usage_index = tracker.transcription_attempt() if tracker else None
        result = client.audio.transcriptions.create(model=model, file=(os.path.basename(name), data))
        duration = getattr(result, "duration", None)
        if tracker:
            tracker.transcription_result(
                usage_index,
                round(duration * 1000) if isinstance(duration, (int, float)) and duration >= 0 else None,
            )
        return str(result.text)[:MAX_TEXT]
    except Exception as exc:
        return provider_failure("Transcription", exc)


def transcribe_deepseek(data, timeout=60):
    """Convert short audio locally and use DeepSeek's standalone ASR endpoint."""
    import subprocess
    import time
    import wave

    import requests

    key = os.getenv("TRANSCRIPTION_API_KEY") or os.getenv("LLM_API_KEY")
    if not key:
        return "Transcription unavailable: DeepSeek API key is not configured."
    if len(data) > MAX_BYTES:
        return "Transcription unavailable: attachment exceeds size limit."
    deadline = time.monotonic() + timeout
    try:
        # Limit decoded output to 121 seconds so overlong audio is rejected, not truncated.
        from querykestrel.media import ffmpeg_path

        converted = subprocess.run(
            [
                ffmpeg_path(),
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-vn",
                "-t",
                "121",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=max(0.1, deadline - time.monotonic()),
            check=False,
        )
        if converted.returncode != 0 or not converted.stdout or len(converted.stdout) % 2:
            return "Transcription unavailable: audio conversion failed."
        if len(converted.stdout) > 120 * 16000 * 2:
            return "Transcription unavailable: audio exceeds 120 seconds."
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(converted.stdout)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "Transcription unavailable: time limit reached."
        from querykestrel.usage import current

        tracker = current()
        usage_index = tracker.transcription_attempt() if tracker else None
        response = requests.post(
            "https://api.deepseek.com/v1/tools/asr",
            headers={"Authorization": "Bearer " + key},
            files={"file": ("audio.wav", out.getvalue(), "audio/wav")},
            timeout=remaining,
            allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
        text = payload.get("text")
        if tracker:
            tracker.transcription_result(usage_index, payload.get("duration_ms"))
        if not isinstance(text, str) or not text.strip():
            return "Transcription unavailable: empty response."
        return text.strip()[:MAX_TEXT]
    except FileNotFoundError:
        return "Transcription unavailable: ffmpeg is not installed."
    except Exception as exc:
        return provider_failure("Transcription", exc)


def analyze_spreadsheet(data, request):
    """Perform bounded numeric aggregation and exact-match filtering without code execution."""
    import re
    from decimal import Decimal, InvalidOperation

    from openpyxl import load_workbook

    book = None
    try:
        if len(data) > MAX_BYTES:
            raise ValueError("Attachment exceeds size limit")
        spec = json.loads(request) if isinstance(request, str) else request
        if not isinstance(spec, dict):
            raise ValueError("Request must be an object")
        op = spec.get("operation")
        if op not in ("sum", "count", "average", "min", "max"):
            raise ValueError("Unsupported operation")
        if "columns" in spec:
            columns = spec["columns"]
            if (
                op != "sum"
                or spec.get("group_by")
                or not isinstance(columns, list)
                or not 1 <= len(columns) <= 10
                or not all(isinstance(c, str) and c for c in columns)
                or len(set(columns)) != len(columns)
            ):
                raise ValueError(
                    "Multiple columns require sum and 1-10 distinct column names without grouping"
                )
            totals = {}
            matched = None
            for column in columns:
                single = {k: v for k, v in spec.items() if k != "columns"}
                single["column"] = column
                result = json.loads(analyze_spreadsheet(data, single))
                if "error" in result:
                    return json.dumps({"error": result["error"], "column": column})
                if matched is not None and matched != result["matched_rows"]:
                    raise ValueError("Inconsistent matched rows")
                matched = result["matched_rows"]
                totals[column] = result["value"]
            return json.dumps(
                {
                    "operation": "sum",
                    "matched_rows": matched,
                    "columns": totals,
                    "value": str(sum((Decimal(v) for v in totals.values()), Decimal(0))),
                }
            )
        filters = spec.get("filters", [])
        if not isinstance(filters, list) or len(filters) > 10:
            raise ValueError("Invalid filters")
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        sheet = book[spec["sheet"]]
        header_row = int(spec.get("header_row", 1))
        if (
            header_row < 1
            or header_row > 100
            or (sheet.max_row is not None and sheet.max_row > 100000)
            or (sheet.max_column is not None and sheet.max_column > 100)
        ):
            raise ValueError("Sheet exceeds analysis limits")
        # Read actual row widths even when the workbook omits or understates its dimensions.
        sheet.reset_dimensions()
        rows = sheet.iter_rows(min_row=header_row, max_row=100001, values_only=True)
        header = next(rows)
        if len(header) > 100:
            raise ValueError("Sheet exceeds analysis limits")
        headers = [str(v).strip() if v is not None else "" for v in header]
        if len(set(h for h in headers if h)) != len([h for h in headers if h]):
            raise ValueError("Duplicate column names")
        col = headers.index(spec["column"]) if op != "count" else None
        group_col = headers.index(spec["group_by"]) if spec.get("group_by") else None
        parsed_filters = []
        for f in filters:
            if not isinstance(f, dict) or "equals" not in f:
                raise ValueError("Each filter needs column and equals")
            parsed_filters.append((headers.index(f["column"]), str(f["equals"]).strip().casefold()))
        groups = {}
        matched = 0
        for row_index, row in enumerate(rows, start=header_row + 1):
            if row_index > 100000 or len(row) > 100:
                raise ValueError("Sheet exceeds analysis limits")
            if not any(value is not None for value in row):
                continue

            def cell(i):
                return row[i] if i < len(row) else None

            if not all(
                str(cell(i) if cell(i) is not None else "").strip().casefold() == value
                for i, value in parsed_filters
            ):
                continue
            matched += 1
            group = (
                str(cell(group_col) if cell(group_col) is not None else "")
                if group_col is not None
                else ""
            )
            if len(group) > 500:
                raise ValueError("Group value exceeds limit")
            if group not in groups:
                if len(groups) >= 1000:
                    raise ValueError("Too many groups")
                groups[group] = []
            if col is None:
                groups[group].append(None)
                continue
            value = cell(col)
            if value is None or isinstance(value, bool):
                raise ValueError("Matched row has a missing or nonnumeric value")
            text = str(value).strip()
            negative = False
            if isinstance(value, str):
                negative = text.startswith("(") and text.endswith(")")
                if negative:
                    text = text[1:-1].strip()
                if not re.fullmatch(r"[+-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text):
                    raise ValueError("Matched row has a nonnumeric value")
                if negative and text.startswith(("+", "-")):
                    raise ValueError("Ambiguous numeric sign")
            try:
                number = Decimal(text.replace("$", "").replace(",", ""))
            except InvalidOperation:
                raise ValueError("Matched row has a nonnumeric value")
            if negative:
                number = -number
            if not number.is_finite():
                raise ValueError("Matched row has a non-finite value")
            groups[group].append(number)

        def aggregate(values):
            if op == "count":
                return str(len(values))
            if not values:
                raise ValueError("No matching numeric rows")
            if op == "sum":
                return str(sum(values, Decimal(0)))
            if op == "average":
                return str(sum(values, Decimal(0)) / len(values))
            if op == "min":
                return str(min(values))
            return str(max(values))

        if group_col is not None:
            return json.dumps(
                {
                    "operation": op,
                    "matched_rows": matched,
                    "groups": {k: aggregate(v) for k, v in sorted(groups.items())},
                }
            )
        return json.dumps(
            {"operation": op, "matched_rows": matched, "value": aggregate(groups.get("", []))}
        )
    except (ValueError, KeyError, TypeError, StopIteration, IndexError) as exc:
        return json.dumps({"error": str(exc) or type(exc).__name__})
    except Exception as exc:
        return json.dumps({"error": "Spreadsheet analysis failed: " + type(exc).__name__})
    finally:
        if book is not None:
            book.close()
