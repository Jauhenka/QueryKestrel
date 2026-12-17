"""Recognize a chess attachment while preserving uncertainty about game state."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from querykestrel.chess_recognition_assets import ensure_chess_models


def _run_worker(data, timeout):
    started = time.monotonic()
    directory = ensure_chess_models(timeout=timeout)
    remaining = timeout - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError("Chess recognition deadline exceeded")
    with tempfile.TemporaryDirectory(prefix="chess-recognition-") as temp:
        image = Path(temp) / "board.img"
        image.write_bytes(data)
        python = os.getenv("CHESS_RECOGNITION_PYTHON", sys.executable)
        worker = Path(__file__).resolve().with_name("chess_recognition_worker.py")
        proc = subprocess.run(
            [python, str(worker), str(image), str(directory)],
            capture_output=True,
            text=True,
            timeout=remaining,
            check=True,
        )
    return json.loads(proc.stdout.strip())


def recognize_chessboard(data, timeout=60):
    try:
        import chess

        if os.getenv("CHESS_RECOGNITION_ENABLED", "false").lower() not in ("1", "true", "yes"):
            return {
                "status": "unavailable",
                "reason": "DISABLED",
                "error": "Chessboard recognition is disabled.",
            }
        if not isinstance(data, bytes) or not data or len(data) > 10 * 1024 * 1024:
            raise ValueError("Invalid image")
        result = _run_worker(data, timeout)
        placement = result.get("placement") if isinstance(result, dict) else None
        board = chess.Board(None)
        board.set_board_fen(placement)
        if (
            len(board.pieces(chess.KING, chess.WHITE)) != 1
            or len(board.pieces(chess.KING, chess.BLACK)) != 1
        ):
            raise ValueError("Recognized board does not have two kings")
        return {
            "status": "ok",
            "placement": board.board_fen(),
            "board_flipped": result.get("board_flipped"),
            "warning": "Image recognition can be wrong. Confirm orientation and game state, including turn, castling and en passant, before engine analysis.",
        }
    except (TimeoutError, subprocess.TimeoutExpired):
        return {
            "status": "unavailable",
            "reason": "TIMEOUT",
            "error": "Chessboard recognition timed out.",
        }
    except Exception:
        return {
            "status": "unavailable",
            "reason": "UNAVAILABLE",
            "error": "Chessboard recognition unavailable or incomplete.",
        }
