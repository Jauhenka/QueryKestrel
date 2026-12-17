"""Bounded, deterministic XLSX inspection without evaluating formulas."""

import io
import json
import re
import zipfile
from datetime import date, datetime, time

from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string, get_column_letter
from openpyxl.utils.cell import range_boundaries

OPS = ("metadata", "used_range", "cell", "range", "row", "column", "search")
MAX_CELLS = 400
MAX_POPULATED = 50000
MAX_ROW = 50000
MAX_COLUMN = 1000


def _safe_color(c):
    if c is None:
        return None
    t = c.type
    return {
        "type": t,
        "rgb": c.rgb if t == "rgb" else None,
        "indexed": c.indexed if t == "indexed" else None,
        "theme": c.theme if t == "theme" else None,
        "tint": c.tint,
    }


def _value(v):
    if isinstance(v, (datetime, date, time)):
        return v.isoformat()
    if isinstance(v, str):
        return v[:1000]
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    return str(v)[:1000]


def _validate_archive(data):
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("Workbook exceeds 10 MiB limit")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            items = z.infolist()
            if len(items) > 1000 or sum(x.file_size for x in items) > 40 * 1024 * 1024:
                raise ValueError("Workbook expanded-size limit exceeded")
            if any(x.file_size > 20 * 1024 * 1024 or x.flag_bits & 1 for x in items):
                raise ValueError("Workbook member limit exceeded")
            if any(
                x.file_size > 1024 * 1024 and x.file_size > max(1, x.compress_size) * 200 for x in items
            ):
                raise ValueError("Workbook compression ratio limit exceeded")
            sheet_count = 0
            total_cells = 0
            for x in items:
                if not (x.filename.startswith("xl/worksheets/") and x.filename.endswith(".xml")):
                    continue
                sheet_count += 1
                raw = z.read(x)
                total_cells += len(re.findall(rb"<(?:\w+:)?c(?:\s|>)", raw))
                if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
                    raise ValueError("Workbook XML declarations are not allowed")
                merges = re.findall(rb'<(?:\w+:)?mergeCell\b[^>]*\bref=["\']([^"\']+)', raw)
                if len(merges) > 1000:
                    raise ValueError("Workbook merged range limit exceeded")
                for merge in merges:
                    try:
                        a, b, c, d = range_boundaries(merge.decode("ascii"))
                        if (
                            None in (a, b, c, d)
                            or (c - a + 1) * (d - b + 1) > MAX_CELLS
                            or c > MAX_COLUMN
                            or d > MAX_ROW
                        ):
                            raise ValueError()
                    except (ValueError, TypeError, UnicodeError):
                        raise ValueError("Workbook merged range limit exceeded")
            if sheet_count > 100 or total_cells > MAX_POPULATED:
                raise ValueError("Workbook cell or sheet count limit exceeded")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid XLSX workbook") from exc


def _bounds(rng):
    try:
        a, b, c, d = range_boundaries(rng)
    except (TypeError, ValueError):
        raise ValueError("Invalid range; use A1:B2")
    if (
        None in (a, b, c, d)
        or min(a, b) < 1
        or c > MAX_COLUMN
        or d > MAX_ROW
        or a > c
        or b > d
        or (c - a + 1) * (d - b + 1) > MAX_CELLS
    ):
        raise ValueError("Range limit: at most 400 cells; rows 1-50000, columns A-ALL")
    return a, b, c, d


def _cell(sheet, cached, row, col):
    c = sheet.cell(row, col)
    coord = c.coordinate
    value = _value(c.value)
    formula = value if c.data_type == "f" else None
    merged = next((str(r) for r in sheet.merged_cells.ranges if coord in r), None)
    return {
        "coordinate": coord,
        "value": value,
        "formula": formula,
        "cached_value": _value(cached.cell(row, col).value) if formula else None,
        "merged_range": merged,
        "style": {
            "fill": _safe_color(c.fill.fgColor),
            "fill_type": c.fill.fill_type,
            "font_color": _safe_color(c.font.color),
            "number_format": c.number_format,
            "border": {
                k: getattr(getattr(c.border, k), "style", None)
                for k in ("left", "right", "top", "bottom")
            },
        },
    }


def inspect_workbook(data, request):
    spec = json.loads(request) if isinstance(request, str) else request
    if not isinstance(spec, dict):
        raise ValueError("Request must be a JSON object")
    op = spec.get("operation")
    if op not in OPS:
        raise ValueError("Supported operations: " + ", ".join(OPS) + "; ranges limited to 400 cells")
    _validate_archive(data)
    book = cached = declared = None
    try:
        book = load_workbook(io.BytesIO(data), data_only=False, read_only=False, keep_links=False)
        cached = load_workbook(io.BytesIO(data), data_only=True, read_only=False, keep_links=False)
        declared = load_workbook(io.BytesIO(data), data_only=False, read_only=True, keep_links=False)
        if len(book.worksheets) > 100:
            raise ValueError("Workbook sheet count limit exceeded")
        if any(
            len(s._cells) > MAX_POPULATED or len(s.merged_cells.ranges) > 1000 for s in book.worksheets
        ):
            raise ValueError("Workbook cell or merged range limit exceeded")

        def used(s):
            cells = [c for c in s._cells.values() if c.value is not None]
            if not cells:
                return None
            if any(c.row > MAX_ROW or c.column > MAX_COLUMN for c in cells):
                raise ValueError("Workbook used-range limit exceeded")
            return f"{get_column_letter(min(c.column for c in cells))}{min(c.row for c in cells)}:{get_column_letter(max(c.column for c in cells))}{max(c.row for c in cells)}"

        if op == "metadata":
            return {
                "operation": op,
                "sheets": [
                    {
                        "name": s.title,
                        "declared_max_row": declared[s.title].max_row,
                        "declared_max_column": declared[s.title].max_column,
                        "loaded_max_row": s.max_row,
                        "loaded_max_column": s.max_column,
                        "used_range": used(s),
                        "merged_ranges": [str(x) for x in s.merged_cells.ranges],
                    }
                    for s in book.worksheets
                ],
            }
        name = spec.get("sheet")
        if name not in book.sheetnames:
            raise ValueError("Invalid sheet; use metadata operation to list sheets")
        sheet = book[name]
        cs = cached[name]
        actual = used(sheet)
        if op == "used_range":
            return {
                "operation": op,
                "sheet": name,
                "used_range": actual,
                "merged_ranges": [str(x) for x in sheet.merged_cells.ranges],
            }
        if op == "search":
            query = spec.get("query")
            if not isinstance(query, str) or not query or len(query) > 200:
                raise ValueError("Search query must contain 1-200 characters")
            matches = []
            for c in list(sheet._cells.values()):
                if c.value is not None and query.casefold() in str(c.value).casefold():
                    matches.append(_cell(sheet, cs, c.row, c.column))
                    if len(matches) > MAX_CELLS:
                        break
            return {
                "operation": op,
                "matches": matches[:MAX_CELLS],
                "truncated": len(matches) > MAX_CELLS,
            }
        if op == "cell":
            cell = spec.get("cell", "")
            if not isinstance(cell, str) or not re.fullmatch(r"[A-Za-z]{1,3}[1-9]\d{0,4}", cell):
                raise ValueError("Invalid cell; use A1 notation")
            bounds = _bounds(cell)
        elif op == "range":
            bounds = _bounds(spec.get("range"))
        elif op == "row":
            n = spec.get("row")
            if type(n) != int or not 1 <= n <= MAX_ROW:
                raise ValueError("Row must be 1-50000")
            end = min(sheet.max_column, MAX_CELLS)
            bounds = _bounds(f"A{n}:{get_column_letter(end)}{n}")
        else:
            column = spec.get("column")
            if not isinstance(column, str) or not re.fullmatch(r"[A-Za-z]{1,3}", column):
                raise ValueError("Column must be A-ALL")
            n = column_index_from_string(column.upper())
            if n > MAX_COLUMN:
                raise ValueError("Column must be A-ALL")
            end = min(sheet.max_row, MAX_CELLS)
            bounds = _bounds(f"{column}1:{column}{end}")
        a, b, c, d = bounds
        return {
            "operation": op,
            "sheet": name,
            "cells": [_cell(sheet, cs, row, col) for row in range(b, d + 1) for col in range(a, c + 1)],
            "truncated": op in ("row", "column")
            and (sheet.max_column if op == "row" else sheet.max_row) > MAX_CELLS,
        }
    finally:
        if book:
            book.close()
        if cached:
            cached.close()
        if declared:
            declared.close()


def serialize_inspection(result, limit=9500):
    """Return valid JSON even when individual results exceed the context budget."""
    result = dict(result)

    def encode():
        return json.dumps(result, ensure_ascii=False)

    text = encode()
    for field in ("cells", "matches", "sheets", "merged_ranges"):
        if len(text) <= limit:
            break
        if isinstance(result.get(field), list):
            result[field] = list(result[field])
            result["truncated"] = True
            while result[field] and len(text) > limit:
                result[field].pop()
                text = encode()
    if len(text) > limit:
        return json.dumps({"error": "Spreadsheet result exceeds output limit; request a smaller range."})
    return text
