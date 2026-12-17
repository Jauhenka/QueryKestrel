"""Load local settings and keep provider credentials scoped to their endpoints."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


def _origin(url):
    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("Expected an HTTP(S) provider URL without embedded credentials.")
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _host(url):
    try:
        scheme, host, port = _origin(url or "")
    except ValueError:
        return ""
    return host if port == (443 if scheme == "https" else 80) else f"{host}:{port}"


def configure():
    load_dotenv(Path.cwd() / ".env", interpolate=False)
    env = os.environ
    env.setdefault("LLM_MODEL", "deepseek-flash")
    env.setdefault("LLM_BASE_URL", "https://api.deepseek.com")
    primary = _origin(env["LLM_BASE_URL"])
    deepseek = _origin("https://api.deepseek.com")
    if primary == deepseek and not env.get("LLM_API_KEY") and env.get("DEEPSEEK_API_KEY"):
        env["LLM_API_KEY"] = env["DEEPSEEK_API_KEY"]
    if not env.get("LLM_API_KEY", "").strip():
        raise ValueError("Set LLM_API_KEY in .env or the process environment.")
    if env.get("VISION_MODEL") and not env.get("VISION_API_KEY"):
        if _origin(env.get("VISION_BASE_URL") or env["LLM_BASE_URL"]) != primary:
            raise ValueError("Set VISION_API_KEY for a separate vision provider.")
    provider = env.get("TRANSCRIPTION_PROVIDER", "openai").strip().lower()
    if not env.get("TRANSCRIPTION_API_KEY"):
        if provider == "deepseek" and primary != deepseek:
            raise ValueError(
                "Set TRANSCRIPTION_API_KEY for DeepSeek audio or change TRANSCRIPTION_PROVIDER."
            )
        if provider != "deepseek" and env.get("TRANSCRIPTION_MODEL"):
            if _origin(env.get("TRANSCRIPTION_BASE_URL") or env["LLM_BASE_URL"]) != primary:
                raise ValueError("Set TRANSCRIPTION_API_KEY for a separate audio provider.")
    if env.get("COMPUTATION_ENABLED", "").lower() in {"true", "1", "yes"}:
        from querykestrel.computation import configured_backend

        configured_backend()
