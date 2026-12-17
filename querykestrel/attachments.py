"""Bounded, non-executing inspection of ZIP members and textual PDB files."""

import collections
import io
import json
import math
import stat
import zipfile
from pathlib import PurePosixPath

MAX_BYTES = 10 * 1024 * 1024
PDB_RECORDS = {
    "HEADER",
    "TITLE",
    "COMPND",
    "SOURCE",
    "KEYWDS",
    "EXPDTA",
    "AUTHOR",
    "REVDAT",
    "JRNL",
    "REMARK",
    "DBREF",
    "SEQRES",
    "MODRES",
    "HET",
    "HETNAM",
    "FORMUL",
    "HELIX",
    "SHEET",
    "SSBOND",
    "LINK",
    "CISPEP",
    "SITE",
    "CRYST1",
    "ORIGX1",
    "ORIGX2",
    "ORIGX3",
    "SCALE1",
    "SCALE2",
    "SCALE3",
    "MODEL",
    "ATOM",
    "ANISOU",
    "TER",
    "HETATM",
    "ENDMDL",
    "CONECT",
    "MASTER",
    "END",
}


def _pdb_lines(data):
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES or b"\x00" in data:
        raise ValueError("Not a textual protein structure")
    text = data.decode("ascii")
    lines = text.splitlines()
    if len(lines) > 150000:
        raise ValueError("PDB record limit exceeded")
    atoms = [line for line in lines if line.startswith(("ATOM  ", "HETATM"))]
    if not atoms:
        raise ValueError("No protein structure atom records")
    for line in atoms:
        if len(line) < 54:
            raise ValueError("Invalid atom record")
        for x in (line[30:38], line[38:46], line[46:54]):
            if not math.isfinite(float(x)):
                raise ValueError("Invalid coordinate")
    return lines


def is_text_pdb(data):
    try:
        _pdb_lines(data)
        return True
    except (ValueError, UnicodeError, TypeError):
        return False


def inspect_pdb(data):
    try:
        lines = _pdb_lines(data)
        atoms = [x for x in lines if x.startswith(("ATOM  ", "HETATM"))]
        residues = set()
        chains = set()
        elements = collections.Counter()
        for line in atoms:
            chain = line[21:22].strip() or "(blank)"
            chains.add(chain)
            residues.add((chain, line[22:26], line[26:27], line[17:20]))
            element = line[76:78].strip() if len(line) >= 78 else ""
            elements[element or "unknown"] += 1
        title = " ".join(x[10:].strip() for x in lines if x.startswith("TITLE "))[:500]
        counts = collections.Counter(
            record if record in PDB_RECORDS else "OTHER"
            for line in lines
            if (record := line[:6].strip())
        )
        return json.dumps(
            {
                "format": "textual Protein Data Bank",
                "record_counts": dict(counts),
                "atom_records": len(atoms),
                "chains": sorted(chains),
                "residue_count": len(residues),
                "elements": dict(elements),
                "title": title,
            },
            ensure_ascii=False,
        )
    except (ValueError, UnicodeError, TypeError):
        return "Unsupported or invalid PDB structure."


def inspect_archive_member(data, member, request=""):
    from querykestrel.resolver import validate_attachment
    from querykestrel.tools import analyze_spreadsheet, inspect_attachment

    try:
        if (
            not isinstance(data, bytes)
            or not data
            or len(data) > MAX_BYTES
            or not isinstance(member, str)
            or not member
        ):
            raise ValueError("Invalid archive")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = z.infolist()
            seen = set()
            if len(entries) > 100 or sum(e.file_size for e in entries) > MAX_BYTES:
                return "Archive exceeds resource limits."
            for e in entries:
                name = e.filename
                p = PurePosixPath(name.replace("\\", "/"))
                if (
                    p.is_absolute()
                    or ".." in p.parts
                    or ":" in name
                    or "\x00" in name
                    or name in seen
                    or stat.S_ISLNK(e.external_attr >> 16)
                    or e.flag_bits & 1
                ):
                    return "Unsafe archive entry rejected."
                seen.add(name)
                if e.file_size > 0 and (not e.compress_size or e.file_size / e.compress_size > 100):
                    return "Archive exceeds compression ratio limit."
            matches = [e for e in entries if e.filename == member and not e.is_dir()]
            if len(matches) != 1:
                return "Archive member unavailable."
            entry = matches[0]
            name = PurePosixPath(entry.filename.replace("\\", "/")).name
            if name.lower().endswith(".zip"):
                return "Unsupported archive member type."
            contents = z.read(entry)
            problem = validate_attachment(name, contents)
            if problem:
                return "Archive member unavailable: " + problem
            if request and name.lower().endswith((".xlsx", ".xlsm")):
                return analyze_spreadsheet(contents, request)
            if request:
                return "Archive member analysis request requires a spreadsheet."
            return inspect_attachment(name, contents)
    except (ValueError, TypeError, UnicodeError, zipfile.BadZipFile, RuntimeError, KeyError):
        return "Archive member unavailable or invalid."
