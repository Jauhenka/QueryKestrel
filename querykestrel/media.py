"""Locate a local FFmpeg executable without changing the host PATH."""

import shutil


def ffmpeg_path():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError) as exc:
        raise FileNotFoundError("ffmpeg unavailable") from exc
