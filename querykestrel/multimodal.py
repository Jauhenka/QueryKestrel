"""Bounded helpers for multimodal evidence, with uncertainty kept explicit."""


def compare_chess_reading(placement, text):
    """Compare explicitly labelled vision squares; missing or conflicting text stays unknown."""
    import re

    try:
        import chess

        board = chess.Board(None)
        board.set_board_fen(placement)
        if not isinstance(text, str):
            raise ValueError()
        clean = text.replace("*", "").replace("`", "")
        pattern = r"(?im)^\s*[-*]?\s*([a-h][1-8])\s*[:=]\s*(empty|white\s+(?:king|queen|rook|bishop|knight|pawn)|black\s+(?:king|queen|rook|bishop|knight|pawn))\b"
        values = {}
        conflicts = set()
        symbols = {"king": "k", "queen": "q", "rook": "r", "bishop": "b", "knight": "n", "pawn": "p"}
        for square, description in re.findall(pattern, clean):
            square = square.lower()
            description = description.lower()
            symbol = "." if description == "empty" else symbols[description.split()[1]]
            if description.startswith("white "):
                symbol = symbol.upper()
            if square in values and values[square] != symbol:
                conflicts.add(square)
            values[square] = symbol
        for square in conflicts:
            values.pop(square, None)
        disagreements = sorted(
            square
            for square, value in values.items()
            if (
                board.piece_at(chess.parse_square(square)).symbol()
                if board.piece_at(chess.parse_square(square))
                else "."
            )
            != value
        )
        return {
            "status": "compared" if values else "incomplete",
            "checked": len(values),
            "disagreements": disagreements,
            "unresolved": sorted(conflicts),
            "warning": "Only explicitly labelled squares are compared; agreement is not proof of correctness.",
        }
    except (TypeError, ValueError, ImportError):
        return {"status": "incomplete", "checked": 0, "disagreements": [], "unresolved": []}


def best_effort_chess_move(question, evidence):
    """Return a legal engine suggestion only with explicit turn and corroborated placement."""
    import json
    import re

    try:
        import chess

        reads = [e for e in evidence if e.get("ok") and e.get("tool") == "recognize_chessboard"]
        engines = [e for e in evidence if e.get("ok") and e.get("tool") == "chess_best_move"]
        if not reads or not engines:
            return None
        placement = json.loads(reads[-1]["excerpt"])["placement"]
        result = json.loads(engines[-1]["excerpt"])
        if result.get("status") != "ok":
            return None
        board = chess.Board(result["fen"])
        if not board.is_valid() or board.board_fen() != placement:
            return None
        color = "white" if board.turn else "black"
        if not re.search(
            r"\b" + color + r"(?:'s|\u2019s)?\s+(?:to\s+move|turn)\b|\bmove\s+for\s+" + color + r"\b",
            question,
            re.I,
        ):
            return None
        if board.castling_rights or board.ep_square is not None:
            return None
        # A king and rook both on their starting squares leave castling history unknown.
        for side, king, rooks in (
            (chess.WHITE, chess.E1, (chess.A1, chess.H1)),
            (chess.BLACK, chess.E8, (chess.A8, chess.H8)),
        ):
            if board.piece_at(king) == chess.Piece(chess.KING, side) and any(
                board.piece_at(sq) == chess.Piece(chess.ROOK, side) for sq in rooks
            ):
                return None
        # An adjacent opponent pawn could have made a double move on the prior turn.
        mover = not board.turn
        rank = 3 if mover == chess.WHITE else 4
        for file in range(8):
            square = chess.square(file, rank)
            if board.piece_at(square) == chess.Piece(chess.PAWN, mover):
                if any(
                    0 <= f < 8
                    and board.piece_at(chess.square(f, rank)) == chess.Piece(chess.PAWN, board.turn)
                    for f in (file - 1, file + 1)
                ):
                    return None
        comparisons = []
        for entry in evidence:
            text = entry.get("excerpt", "")
            if (
                entry.get("ok")
                and entry.get("tool") == "analyze_attachment_image"
                and isinstance(text, str)
                and text.startswith("Structured chess comparison: ")
            ):
                comparisons.append(json.loads(text.split("\n", 1)[0].split(": ", 1)[1]))
        if not comparisons or not any(c.get("checked", 0) == 64 for c in comparisons):
            return None
        if any(c.get("disagreements") or c.get("unresolved") for c in comparisons):
            return None
        move = board.parse_san(result["best_move"])
        return board.san(move)
    except (KeyError, ValueError, TypeError, AttributeError, ImportError):
        return None


def reconcile_chess(observations, state):
    """Compare square-labelled readings; do not infer unseen squares or game state."""
    try:
        import chess

        if (
            not isinstance(observations, list)
            or not 2 <= len(observations) <= 4
            or not all(
                isinstance(x, dict)
                and isinstance(x.get("evidence_id"), str)
                and isinstance(x.get("squares"), dict)
                for x in observations
            )
        ):
            return {"status": "invalid", "error": "Provide two to four square observation maps."}
        ids = [obs["evidence_id"] for obs in observations]
        if len(set(ids)) != len(ids) or any(not x or len(x) > 64 for x in ids):
            return {"status": "invalid", "error": "Distinct evidence IDs are required."}
        if not isinstance(state, dict):
            return {"status": "invalid", "error": "State must be an object."}
        names = {chess.square_name(s) for s in chess.SQUARES}
        maps = [obs["squares"] for obs in observations]
        for obs in maps:
            if len(obs) > 64 or any(
                k not in names or not isinstance(v, str) or v not in ".?PNBRQKpnbrqk" or len(v) != 1
                for k, v in obs.items()
            ):
                return {"status": "invalid", "error": "Invalid square or piece."}
        uncertain = []
        agreed = {}
        for name in sorted(names):
            values = [obs[name] for obs in maps if name in obs and obs[name] != "?"]
            if len(values) < 2 or len(set(values)) != 1:
                uncertain.append(name)
            else:
                agreed[name] = values[0]
        needed = ("turn", "castling", "en_passant", "halfmove", "fullmove")
        missing = [key for key in needed if key not in state or state[key] is None or state[key] == "?"]
        if uncertain or missing:
            return {"status": "incomplete", "uncertain_squares": uncertain, "missing_state": missing}
        if (
            state["turn"] not in ("w", "b")
            or not isinstance(state["castling"], str)
            or not isinstance(state["en_passant"], str)
            or type(state["halfmove"]) is not int
            or type(state["fullmove"]) is not int
        ):
            return {"status": "invalid", "error": "Invalid explicit game state."}
        board = chess.Board(None)
        for name, piece in agreed.items():
            if piece != ".":
                board.set_piece_at(chess.parse_square(name), chess.Piece.from_symbol(piece))
        fen = f"{board.board_fen()} {state['turn']} {state['castling']} {state['en_passant']} {state['halfmove']} {state['fullmove']}"
        check = chess.Board(fen)
        if not check.is_valid():
            return {"status": "invalid_position", "board_status": check.status()}
        return {
            "status": "ready",
            "fen": fen,
            "source_evidence_ids": ids,
            "warning": "Agreement does not prove the visual readings or supplied game state are correct.",
        }
    except (ValueError, TypeError, ImportError):
        return {"status": "invalid", "error": "Position could not be validated."}


def transcribe_segment(name, data, start, duration, transcriber, timeout=60):
    """Transcribe a bounded interval; times are offsets into the original audio."""
    import math
    import subprocess
    import time

    try:
        start = float(start)
        duration = float(duration)
        if (
            not math.isfinite(start)
            or not math.isfinite(duration)
            or start < 0
            or duration <= 0
            or duration > 30
            or start + duration > 120
            or not isinstance(data, bytes)
            or len(data) > 10 * 1024 * 1024
        ):
            return {
                "status": "invalid",
                "error": "Segment must be within 120 seconds and no longer than 30 seconds.",
            }
        deadline = time.monotonic() + timeout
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
                "-ss",
                str(start),
                "-t",
                str(duration),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                "pipe:1",
            ],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=max(0.1, deadline - time.monotonic()),
            check=False,
        )
        if converted.returncode or not converted.stdout or len(converted.stdout) > 1100000:
            return {"status": "unavailable", "error": "Segment conversion failed."}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "unavailable", "error": "Segment time limit reached."}
        text = transcriber("segment.wav", converted.stdout, remaining)
        if (
            not isinstance(text, str)
            or not text.strip()
            or text.lower().startswith(
                ("transcription unavailable", "transcription model is not configured")
            )
        ):
            return {"status": "unavailable", "error": "Segment transcription failed."}
        return {
            "status": "ok",
            "start_seconds": start,
            "end_seconds": start + duration,
            "text": text[:12000],
            "warning": "Segment boundaries and recognition can omit context; compare with overlapping segments.",
        }
    except (ValueError, TypeError, FileNotFoundError, subprocess.TimeoutExpired):
        return {"status": "unavailable", "error": "Segment could not be processed."}


def inspect_video_frames(url, timestamps, prompt, fetch, vision, timeout=60):
    """Inspect at most four chosen frames from a directly accessible public video."""
    import math
    import subprocess
    import time

    try:
        if (
            not isinstance(timestamps, list)
            or not 1 <= len(timestamps) <= 4
            or any(
                type(t) not in (int, float) or not math.isfinite(t) or t < 0 or t > 600
                for t in timestamps
            )
        ):
            return {"status": "invalid", "error": "Specify 1 to 4 timestamps between 0 and 600 seconds."}
        if not isinstance(prompt, str) or len(prompt) > 1000:
            return {"status": "invalid", "error": "Invalid frame prompt."}
        deadline = time.monotonic() + timeout
        _, content_type, data = fetch(url)
        if (
            not content_type.startswith("video/")
            or not isinstance(data, bytes)
            or not data
            or len(data) > 10 * 1024 * 1024
        ):
            return {
                "status": "unavailable",
                "error": "A directly accessible public video up to 10 MiB is required.",
            }
        frames = []
        for seconds in timestamps:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            from querykestrel.media import ffmpeg_path

            frame = subprocess.run(
                [
                    ffmpeg_path(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "pipe",
                    "-i",
                    "pipe:0",
                    "-ss",
                    str(seconds),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=960:960:force_original_aspect_ratio=decrease",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                input=data,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=max(0.1, remaining),
                check=False,
            )
            if frame.returncode or not frame.stdout or len(frame.stdout) > 5 * 1024 * 1024:
                frames.append({"seconds": seconds, "status": "unavailable"})
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            description = vision("frame.png", frame.stdout, prompt, remaining)
            if (
                not isinstance(description, str)
                or not description.strip()
                or description.lower().startswith(("vision unavailable", "vision model"))
            ):
                frames.append({"seconds": seconds, "status": "unavailable"})
                continue
            frames.append({"seconds": seconds, "status": "ok", "description": description[:1500]})
        successful = sum(f["status"] == "ok" for f in frames)
        status = "ok" if successful == len(timestamps) else "partial" if successful else "unavailable"
        return {
            "status": status,
            "frames": frames,
            "limitation": "Only selected instants were sampled; they cannot establish the maximum over the entire video.",
        }
    except Exception:
        return {"status": "unavailable", "error": "Public video frames could not be inspected."}
