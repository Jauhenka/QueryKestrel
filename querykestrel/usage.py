"""Usage accounting: missing provider fields remain unknown, never zero-filled."""

import contextvars
import math

_current = contextvars.ContextVar("querykestrel_usage", default=None)


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _integer(value):
    return value if type(value) is int and value >= 0 else None


def _rate(env, name):
    try:
        x = float(env[name])
        return x if math.isfinite(x) and x >= 0 else None
    except (KeyError, TypeError, ValueError):
        return None


class UsageTracker:
    def __init__(self):
        self.primary = []
        self.vision = []
        self.transcription = []

    def primary_attempt(self):
        self.primary.append(None)
        return len(self.primary) - 1

    def primary_result(self, index, usage):
        self.primary[index] = usage

    def record_primary(self, usage):
        self.primary_result(self.primary_attempt(), usage)

    def vision_attempt(self):
        self.vision.append(None)
        return len(self.vision) - 1

    def vision_result(self, index, usage):
        self.vision[index] = usage

    def transcription_attempt(self):
        self.transcription.append(None)
        return len(self.transcription) - 1

    def transcription_result(self, index, duration_ms):
        self.transcription[index] = _integer(duration_ms)

    def _model_summary(self, entries, env, prefix):
        def total(getter):
            vals = [_integer(getter(u)) for u in entries]
            return sum(vals) if all(v is not None for v in vals) else None

        inp = total(lambda u: _get(u, "prompt_tokens"))
        out = total(lambda u: _get(u, "completion_tokens"))

        def cached_value(u):
            value = _get(_get(u, "prompt_tokens_details"), "cached_tokens")
            return value if value is not None else _get(u, "prompt_cache_hit_tokens")

        cached = total(cached_value)
        reasoning = total(lambda u: _get(_get(u, "completion_tokens_details"), "reasoning_tokens"))
        a = _rate(env, prefix + "_INPUT_PER_MILLION")
        b = _rate(env, prefix + "_OUTPUT_PER_MILLION")
        c = _rate(env, prefix + "_CACHED_PER_MILLION")
        cost = 0.0 if not entries else None
        if (
            inp is not None
            and out is not None
            and cached is not None
            and cached <= inp
            and a is not None
            and b is not None
            and (cached == 0 or c is not None)
        ):
            cost = ((inp - cached) * a + cached * (c or 0) + out * b) / 1000000
        return {
            "calls": len(entries),
            "input_tokens": inp,
            "output_tokens": out,
            "cached_tokens": cached,
            "reasoning_tokens": reasoning,
            "estimated_cost_usd": cost,
        }

    def summary(self, env):
        from querykestrel.config import _host

        duration = sum(self.transcription) if all(x is not None for x in self.transcription) else None
        rate = _rate(env, "ASR_PER_HOUR")
        rounding = str(env.get("ASR_ROUND_UP_SECONDS", "")).lower()
        bill_ms = (
            (
                sum(math.ceil(x / 1000) * 1000 for x in self.transcription)
                if rounding in ("1", "true", "yes")
                else duration
                if rounding in ("0", "false", "no")
                else None
            )
            if duration is not None
            else None
        )
        cost = (
            0.0
            if not self.transcription
            else bill_ms / 3600000 * rate
            if bill_ms is not None and rate is not None
            else None
        )
        return {
            "primary": {
                "provider_host": _host(env.get("LLM_BASE_URL")) or None,
                **self._model_summary(self.primary, env, "PRIMARY"),
            },
            "vision": {
                "provider_host": _host(env.get("VISION_BASE_URL") or env.get("LLM_BASE_URL")) or None,
                **self._model_summary(self.vision, env, "VISION"),
            },
            "transcription": {
                "provider": env.get("TRANSCRIPTION_PROVIDER", "openai"),
                "calls": len(self.transcription),
                "duration_ms": duration,
                "estimated_cost_usd": cost,
            },
            "actual_provider_billing_usd": None,
            "billing_note": "Provider billing not retrieved; estimates depend on configured rates and complete usage.",
        }


def current():
    return _current.get()
