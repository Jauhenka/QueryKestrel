"""Bounded, reusable checks; findings do not silently rewrite candidate answers."""

import re
from decimal import Decimal, InvalidOperation


def analyze_commutativity(text):
    """Compare a bounded square Markdown operation table, or return None if unclear."""
    if not isinstance(text, str) or len(text) > 30000:
        return None
    rows = []
    normalized = re.sub(r"\|[ \t]+\|", "|\n|", text)
    for line in normalized.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [x.strip() for x in line[1:-1].split("|")]
        if len(cells) > 1:
            rows.append(cells)
    for index, header in enumerate(rows):
        labels = header[1:]
        if (
            not 2 <= len(labels) <= 20
            or len(set(labels)) != len(labels)
            or not all(re.fullmatch(r"[\w.-]{1,40}", x) for x in labels)
        ):
            continue
        remaining = rows[index + 1 :]
        if remaining and all(re.fullmatch(r":?-{3,}:?", x) for x in remaining[0]):
            remaining = remaining[1:]
        if len(remaining) < len(labels):
            continue
        data = remaining[: len(labels)]
        if any(
            len(row) != len(labels) + 1 or row[0] != labels[i] or any(x not in labels for x in row[1:])
            for i, row in enumerate(data)
        ):
            continue
        counterexamples = []
        involved = set()
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if data[i][j + 1] != data[j][i + 1]:
                    counterexamples.append(
                        {
                            "left": labels[i],
                            "right": labels[j],
                            "left_right": data[i][j + 1],
                            "right_left": data[j][i + 1],
                        }
                    )
                    involved.update((labels[i], labels[j]))
        return {
            "commutative": not counterexamples,
            "counterexamples": counterexamples,
            "involved_elements": sorted(involved),
        }
    return None


def inspect_chess(fen, move=""):
    """Inspect an explicit full FEN; never infer missing position state."""
    try:
        import chess

        if not isinstance(fen, str) or len(fen) > 200 or len(fen.split()) != 6:
            raise ValueError("full FEN required")
        board = chess.Board(fen)
        if not board.is_valid():
            return {"status": "invalid_position", "board_status": board.status()}
        result = {
            "status": "valid_position",
            "fen": board.fen(),
            "legal_moves": [board.san(m) for m in board.legal_moves],
            "checkmate": board.is_checkmate(),
            "terminal": board.is_game_over(),
        }
        mates = []
        for legal_move in list(board.legal_moves):
            san_move = board.san(legal_move)
            board.push(legal_move)
            if board.is_checkmate():
                mates.append(san_move)
            board.pop()
        result["mate_in_one"] = mates
        if move:
            try:
                parsed = board.parse_san(move)
                san = board.san(parsed)
                if ("x" in move) != board.is_capture(parsed) or ("#" in move and not san.endswith("#")):
                    result["status"] = "illegal"
                else:
                    result.update(status="legal", san=san)
            except ValueError:
                result["status"] = "illegal"
        return result
    except (ImportError, ValueError, TypeError):
        return {"status": "unavailable", "reason": "valid complete FEN and chess library required"}


def _stockfish_path():
    import os
    import shutil

    configured = os.getenv("STOCKFISH_PATH", "").strip()
    if configured:
        return configured
    return shutil.which("stockfish") or (
        "/usr/games/stockfish" if os.path.isfile("/usr/games/stockfish") else None
    )


def find_best_chess_move(fen, max_seconds=2):
    """Run a bounded engine search for an assumed complete position."""
    import math

    try:
        import chess
        import chess.engine

        if not isinstance(fen, str) or len(fen) > 200 or len(fen.split()) != 6:
            return {"status": "invalid", "reason": "A complete FEN is required."}
        board = chess.Board(fen)
        if not board.is_valid():
            return {"status": "invalid", "reason": "Invalid chess position."}
        if board.is_game_over():
            return {"status": "terminal", "reason": "The position is already finished."}
        if (
            not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds)
            or max_seconds < 0.1
        ):
            return {"status": "unavailable", "reason": "Insufficient time for engine analysis."}
        path = _stockfish_path()
        if not path:
            return {
                "status": "unavailable",
                "reason": "Stockfish engine is not installed or configured.",
            }
        engine = None
        try:
            engine = chess.engine.SimpleEngine.popen_uci(path, timeout=2.0)
            engine.configure({"Threads": 1, "Hash": 16})
            info = engine.analyse(board, chess.engine.Limit(time=min(2.0, max_seconds)))
            variation = info.get("pv") or []
            if not variation or variation[0] not in board.legal_moves:
                return {"status": "unavailable", "reason": "Engine returned no legal move."}
            position = board.copy()
            san = []
            for move in variation[:12]:
                if move not in position.legal_moves:
                    break
                san.append(position.san(move))
                position.push(move)
            score = info.get("score")
            relative = score.pov(board.turn) if score is not None else None
            return {
                "status": "ok",
                "fen": board.fen(),
                "best_move": san[0],
                "principal_variation": san,
                "score_pov": "white" if board.turn == chess.WHITE else "black",
                "score_cp": relative.score() if relative is not None else None,
                "mate_in": relative.mate() if relative is not None else None,
                "depth": info.get("depth"),
                "interpretation": "Engine analysis assumes the supplied position is correct; a finite search does not guarantee a win.",
            }
        except Exception:
            return {"status": "unavailable", "reason": "Chess engine could not complete analysis."}
        finally:
            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    engine.close()
    except (ValueError, TypeError):
        return {"status": "invalid", "reason": "A valid complete FEN is required."}
    except Exception:
        return {"status": "unavailable", "reason": "Chess engine could not complete analysis."}


def validate_numeric(candidate, expected):
    try:
        return {
            "validator": "numeric",
            "status": "match"
            if Decimal(candidate.strip().replace(",", "").replace("$", "")) == Decimal(str(expected))
            else "mismatch",
        }
    except (InvalidOperation, ValueError, AttributeError):
        return {"validator": "numeric", "status": "not_applicable"}


def validate_enumerated_list(candidate, expected):
    """Compare only when caller supplies an authoritative set, not raw mentions."""
    if not isinstance(expected, list) or not all(isinstance(x, str) for x in expected):
        return {"validator": "enumerated_list", "status": "not_applicable"}
    actual = [x.strip().casefold() for x in candidate.split(",") if x.strip()]
    missing = sorted(set(x.casefold() for x in expected) - set(actual))
    extra = sorted(set(actual) - set(x.casefold() for x in expected))
    return {
        "validator": "enumerated_list",
        "status": "mismatch" if missing or extra else "match",
        "missing": missing,
        "extra": extra,
    }


def validate_format(question, candidate):
    if re.search(r"comma[ -](?:separated|delimited)", question, re.I) and (
        "\n" in candidate or ";" in candidate
    ):
        return {"validator": "format", "status": "mismatch", "reason": "requested comma-separated list"}
    return {"validator": "format", "status": "no_issue_detected"}


def validate_provenance(evidence_ids, evidence):
    index = {e.get("id"): e for e in evidence}
    bad = [x for x in evidence_ids if x not in index or not index[x].get("ok")]
    return {
        "validator": "provenance",
        "status": "mismatch" if bad else "no_issue_detected",
        "invalid_ids": bad,
    }


def validate_temporal(cutoff, timestamp):
    from datetime import date, datetime

    try:
        cutoff_date = date.fromisoformat(cutoff)
        source_date = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).date()
        return {"validator": "temporal", "status": "match" if source_date <= cutoff_date else "mismatch"}
    except (TypeError, ValueError, AttributeError):
        return {"validator": "temporal", "status": "not_applicable"}


VALIDATORS = {
    "numeric": validate_numeric,
    "enumerated_list": validate_enumerated_list,
    "format": validate_format,
    "provenance": validate_provenance,
    "temporal": validate_temporal,
    "chess": inspect_chess,
}


def normalize_short_answer(question, answer):
    """Normalize unambiguous list separators and bare single-word prose."""
    if not isinstance(question, str) or not isinstance(answer, str):
        return answer
    if re.search(
        r"\b(?:punctuation|verbatim|exact quote|exactly as (?:written|spoken))\b", question, re.I
    ):
        return answer
    if (
        re.search(r"\bUSD\b", question, re.I)
        and re.search(r"\b(?:two|2) decimal places\b", question, re.I)
        and not re.search(r"\b(?:symbol|commas|thousands separator)\b", question, re.I)
    ):
        if re.fullmatch(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}", answer):
            return answer.replace("$", "").replace(",", "")
    if re.search(r"comma[ -](?:separated|delimited)", question, re.I):
        parts = answer.split(",")
        if len(parts) > 1 and all(re.fullmatch(r"[A-Za-z][A-Za-z\s-]*", p.strip()) for p in parts):
            return ", ".join(p.strip() for p in parts)
    quoted = re.fullmatch(r'["\u201c]([A-Za-z]{4,})\.?["\u201d]', answer)
    if quoted:
        return quoted.group(1)
    if re.fullmatch(r"[A-Za-z]{4,}\.", answer):
        return answer[:-1]
    return answer


def audit_item_classification(items, candidate, rows):
    """Compare an independent classification with the answer, without inventing items."""
    if not isinstance(items, list) or not isinstance(rows, list):
        return {"status": "incomplete"}
    expected = {x.casefold(): x for x in items}
    classified = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("item"), str):
            return {"status": "incomplete"}
        key = row["item"].strip().casefold()
        decision = row.get("decision")
        if (
            key not in expected
            or key in classified
            or decision not in ("include", "exclude", "uncertain")
        ):
            return {"status": "incomplete"}
        classified[key] = decision
    if set(classified) != set(expected):
        return {"status": "incomplete"}
    actual = {x.strip().casefold() for x in candidate.split(",") if x.strip()}
    missing = [expected[x] for x in expected if classified[x] == "include" and x not in actual]
    extra = [expected[x] for x in expected if classified[x] == "exclude" and x in actual]
    uncertain = [expected[x] for x in expected if classified[x] == "uncertain"]
    return {
        "status": "mismatch" if missing or extra else "incomplete" if uncertain else "match",
        "missing": missing,
        "extra": extra,
        "uncertain": uncertain,
    }


def audit_batched_items(items, candidate, classify, can_continue, batch_size=5):
    """Classify small groups, retaining partial findings without inventing rows."""
    missing = []
    extra = []
    uncertain = []
    unresolved = []
    for offset in range(0, len(items), batch_size):
        batch = items[offset : offset + batch_size]
        if not can_continue():
            unresolved.extend(items[offset:])
            break
        try:
            result = audit_item_classification(batch, candidate, classify(batch))
        except Exception:
            unresolved.extend(items[offset:])
            break
        if "uncertain" not in result:
            unresolved.extend(batch)
            continue
        missing.extend(result["missing"])
        extra.extend(result["extra"])
        uncertain.extend(result["uncertain"])
        unresolved.extend(result["uncertain"])
    return {
        "status": "mismatch" if missing or extra else "incomplete" if unresolved else "match",
        "missing": missing,
        "extra": extra,
        "uncertain": uncertain,
        "unresolved": unresolved,
    }


def refine_uncertain_items(audit, candidate, rows):
    """Apply one validated second opinion while keeping unresolved classifications explicit."""
    items = audit.get("uncertain", []) if isinstance(audit, dict) else []
    if not items:
        return audit
    check = audit_item_classification(items, candidate, rows)
    if "uncertain" not in check:
        return audit
    uncertain = check["uncertain"]
    unresolved = [x for x in audit.get("unresolved", []) if x not in items or x in uncertain]
    missing = list(audit.get("missing", [])) + check["missing"]
    extra = list(audit.get("extra", [])) + check["extra"]
    return {
        **audit,
        "status": "mismatch" if missing or extra else "incomplete" if unresolved else "match",
        "missing": missing,
        "extra": extra,
        "uncertain": uncertain,
        "unresolved": unresolved,
        "focused_recheck": True,
    }


def audit_transcript_items(transcript, candidate, items):
    """Compare candidate with model-extracted phrases that must occur in the transcript."""
    if (
        not isinstance(transcript, str)
        or len(transcript) >= 2000
        or not isinstance(candidate, str)
        or not isinstance(items, list)
        or not 1 <= len(items) <= 40
    ):
        return {"status": "incomplete"}
    normalized = " ".join(transcript.casefold().split())
    seen = set()
    clean = []
    for item in items:
        if not isinstance(item, str) or not item.strip() or len(item) > 120:
            return {"status": "incomplete"}
        phrase = " ".join(item.casefold().split())
        if phrase in seen or not re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized):
            return {"status": "incomplete"}
        seen.add(phrase)
        clean.append(item.strip())
    compared = validate_enumerated_list(candidate, clean)
    return {"status": compared["status"], "missing": compared["missing"], "extra": compared["extra"]}


def extract_list_items(question):
    """Extract a standalone comma-separated input list, not surrounding prose."""
    if not isinstance(question, str) or not re.search(r"\blist\b", question, re.I):
        return []
    for line in question.splitlines():
        parts = [x.strip() for x in line.strip().split(",")]
        if (
            5 <= len(parts) <= 40
            and all(re.fullmatch(r"[\w][\w '\u2019-]{0,60}", p) for p in parts)
            and len(set(x.casefold() for x in parts)) == len(parts)
        ):
            return parts
    return []
