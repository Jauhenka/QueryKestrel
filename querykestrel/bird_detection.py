"""Bounded local bird detection for directly accessible public video files."""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from querykestrel.media import ffmpeg_path

LIMITATION = (
    "These are estimated individual bird detections, not species. Misses and false positives are possible; "
    "sampled frames cannot establish the maximum over the whole video."
)


def _extract_frame(data, seconds, timeout):
    result = subprocess.run(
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
        timeout=timeout,
        check=False,
    )
    return (
        result.stdout if result.returncode == 0 and 0 < len(result.stdout) <= 5 * 1024 * 1024 else None
    )


def _run_detector(frames, timeout):
    with tempfile.TemporaryDirectory(prefix="bird-frames-") as directory:
        paths = []
        for index, frame in enumerate(frames):
            path = Path(directory) / f"{index}.png"
            path.write_bytes(frame)
            paths.append(str(path))
        worker = Path(__file__).with_name("bird_detection_worker.py")
        python = os.environ.get("BIRD_DETECTION_PYTHON", sys.executable)
        process = subprocess.run(
            [python, str(worker)],
            input=json.dumps(paths),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        result = json.loads(process.stdout)
        if not isinstance(result, list) or len(result) != len(frames):
            raise ValueError("Invalid detector output")
        return result


def detect_birds_in_video(url, timestamps, fetch, timeout=60):
    if (
        not isinstance(timestamps, list)
        or not 1 <= len(timestamps) <= 8
        or any(
            type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= 600 for t in timestamps
        )
    ):
        return {"status": "invalid", "error": "Specify 1 to 8 timestamps between 0 and 600 seconds."}
    deadline = time.monotonic() + timeout
    try:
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
        extracted, frames = [], []
        for seconds in timestamps:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            frame = _extract_frame(data, seconds, max(0.1, remaining))
            if frame:
                extracted.append((seconds, frame))
            else:
                frames.append({"seconds": seconds, "status": "unavailable"})
        if extracted:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            results = _run_detector([frame for _, frame in extracted], remaining)
            frames.extend(
                {"seconds": seconds, "status": "ok", **result}
                for (seconds, _), result in zip(extracted, results)
            )
        successful = sum(frame["status"] == "ok" for frame in frames)
        return {
            "status": "ok"
            if successful == len(timestamps)
            else "partial"
            if successful
            else "unavailable",
            "limitation": LIMITATION,
            "frames": frames,
        }
    except Exception:
        return {
            "status": "unavailable",
            "error": "Bird detection could not process the public video.",
            "limitation": LIMITATION,
        }
