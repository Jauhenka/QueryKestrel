"""Optional execution observations. Content export is explicitly opt-in."""

import json
import logging
import os
import queue
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from querykestrel.failures import ERROR_CATEGORIES

ERROR_CATEGORIES = set(ERROR_CATEGORIES) | {
    "INVALID_URL",
    "UNSUPPORTED_SCHEME",
    "DNS_FAILURE",
    "CONNECTION_FAILURE",
    "HTTP_TIMEOUT",
    "HTTP_NOT_FOUND",
    "HTTP_FORBIDDEN",
    "RATE_LIMITED",
    "UNSUPPORTED_CONTENT_TYPE",
    "CONTENT_EXTRACTION_FAILURE",
    "EMPTY_CONTENT",
    "RESPONSE_TOO_LARGE",
    "CONTAMINATION_FILTER_REJECTION",
}

log = logging.getLogger(__name__)
_lock = threading.Lock()
_export_lock = threading.Lock()
_export_queue = None
_ALLOWED = {
    "node",
    "source",
    "destination",
    "duration_ms",
    "outcome",
    "tool",
    "tool_call_id",
    "evidence_id",
    "step_index",
    "remaining_tools",
    "model_calls",
    "input_tokens",
    "output_tokens",
    "termination_reason",
    "verification_status",
    "result_size",
    "truncated",
    "error_category",
    "cache_hit",
    "budget_denied",
    "max_steps",
    "max_tools",
    "timeout_seconds",
    "evidence_count",
    "verification_retries",
    "audio_segment_attempts",
    "audio_segment_cache_hits",
    "audio_segment_budget_denials",
    "deadline_remaining_ms",
    "deadline_exceeded",
    "requested_timeout_ms",
    "finish_reason",
}
_ALLOWED.update(
    {
        "context_characters",
        "search_calls",
        "browser_actions",
        "duplicate_evidence",
        "unresolved_requirements",
        "research_stage",
        "provider",
    }
)
_NODES = {"analysis", "execution", "tools", "verification", "synthesis", "finalization"}
_TOOLS = {
    "web_search",
    "read_web_page",
    "calculator",
    "read_question_attachment",
    "analyze_spreadsheet",
    "analyze_attachment_image",
    "recognize_chessboard",
    "analyze_pdf_page",
    "transcribe_attachment",
    "transcribe_audio_segment",
    "audio_number_mentions",
    "wikipedia_revision",
    "chess_position",
    "chess_best_move",
    "reconcile_chess",
    "inspect_video_frames",
    "detect_birds_in_video",
    "operation_table_analysis",
}
_TOOLS.add("inspect_archive_member")
_TOOLS.update(("research_inspect", "search_sources"))


def enabled():
    return os.getenv("OBSERVABILITY_ENABLED", "").lower() in ("1", "true", "yes")


def now():
    return datetime.now(timezone.utc).isoformat()


class Recorder:
    def __init__(self, task_id, output=None, enabled=None):
        self.active = globals()["enabled"]() if enabled is None else enabled
        self.run_id = uuid.uuid4().hex
        self.trace_id = uuid.uuid4().hex
        self.task_id = str(task_id)
        self.experiment_id = None
        self.dropped = 0
        self._queue = None
        self._worker = None
        if not self.active:
            return
        self.output = Path(output or (os.getenv("OBSERVABILITY_OUTPUT_DIR", "artifacts/observability")))
        self.experiment_id = uuid.uuid4().hex
        try:
            self.output.mkdir(parents=True, exist_ok=True)
        except Exception:
            self.active = False
            log.warning("observability_output_unavailable")
            return
        if os.getenv("OBSERVABILITY_BACKEND", "local").lower() == "langfuse":
            if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
                self._queue = self._get_export_queue()
            else:
                log.warning("observability_langfuse_credentials_missing")
        self.emit("task_start")

    @staticmethod
    def _get_export_queue():
        global _export_queue
        with _export_lock:
            if _export_queue is None:
                _export_queue = queue.Queue(maxsize=256)
                threading.Thread(target=Recorder._export, args=(_export_queue,), daemon=True).start()
            return _export_queue

    @staticmethod
    def _export(export_queue):
        try:
            from langfuse import get_client

            client = get_client()
            while True:
                payload = export_queue.get()
                if payload is None:
                    break
                try:
                    payload = dict(payload)
                    input_data = payload.pop("_input", None)
                    output_data = payload.pop("_output", None)
                    kwargs = {
                        "name": "querykestrel." + payload["event_type"],
                        "metadata": payload,
                        "trace_context": {"trace_id": payload["trace_id"]},
                    }
                    if input_data is not None:
                        kwargs["input"] = input_data
                    if output_data is not None:
                        kwargs["output"] = output_data
                    with client.start_as_current_observation(**kwargs):
                        pass
                except Exception:
                    log.warning("observability_export_failed")
        except Exception:
            log.warning("observability_export_unavailable")

    def emit(self, event_type, **fields):
        if not self.active:
            return
        try:
            safe = {
                k: v
                for k, v in fields.items()
                if k in _ALLOWED and (v is None or isinstance(v, (bool, int, float, str)))
            }
            for key in ("node", "source", "destination"):
                if key in safe and safe[key] not in _NODES:
                    safe[key] = "unknown"
            if "tool" in safe and safe["tool"] not in _TOOLS:
                safe["tool"] = "unknown"
            if "error_category" in safe and safe["error_category"] not in ERROR_CATEGORIES:
                safe["error_category"] = "UNKNOWN"
            if safe.get("finish_reason") not in (
                None,
                "stop",
                "length",
                "tool_calls",
                "content_filter",
                "function_call",
            ):
                safe["finish_reason"] = "unknown"
            if safe.get("provider") not in (None, "existing", "wikipedia", "brave", "fixture"):
                safe["provider"] = "unknown"
            if safe.get("research_stage") not in (
                None,
                "http",
                "browser_fallback",
                "search",
                "retrieval",
                "progress",
            ):
                safe["research_stage"] = "unknown"
            # Provider IDs and exception text are deliberately excluded.
            for key in (
                "tool_call_id",
                "evidence_id",
                "termination_reason",
                "verification_status",
                "error_category",
                "outcome",
            ):
                if key in safe and isinstance(safe[key], str):
                    safe[key] = (
                        safe[key][:80] if all(c.isalnum() or c in "_-" for c in safe[key]) else "unknown"
                    )
            row = {
                "schema_version": 1,
                "event_id": uuid.uuid4().hex,
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "task_id": self.task_id,
                "trace_id": self.trace_id,
                "timestamp": now(),
                "event_type": event_type,
                **safe,
            }
            with _lock:
                with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if self._queue is not None:
                # Export only canonical UUID task identifiers and locally assigned evidence IDs.
                external = {
                    k: v for k, v in row.items() if k not in ("task_id", "tool_call_id", "evidence_id")
                }
                if re.fullmatch(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", self.task_id):
                    external["task_id"] = self.task_id.lower()
                evidence_id = row.get("evidence_id")
                if isinstance(evidence_id, str) and re.fullmatch(r"E[0-9]{1,9}", evidence_id):
                    external["evidence_id"] = evidence_id
                try:
                    self._queue.put_nowait(external)
                except queue.Full:
                    self.dropped += 1
        except Exception:
            self.dropped += 1
            log.warning("observability_event_failed")

    def capture_debug(self, question, answer, verification, evidence, termination_reason, error):
        """Send bounded task content to Langfuse only when explicitly configured."""
        if (
            not self.active
            or self._queue is None
            or os.getenv("OBSERVABILITY_CAPTURE_CONTENT", "").lower() not in ("1", "true", "yes")
        ):
            return
        try:
            entries = []
            for item in (evidence if isinstance(evidence, list) else [])[:20]:
                if not isinstance(item, dict):
                    continue
                excerpt_limit = (
                    10000 if item.get("tool") in ("read_web_page", "wikipedia_revision") else 2000
                )
                entries.append(
                    {
                        "id": str(item.get("id", ""))[:32],
                        "tool": str(item.get("tool", ""))[:80],
                        "ok": item.get("ok") is True,
                        "excerpt": str(item.get("excerpt", ""))[:excerpt_limit],
                    }
                )
            payload = {
                "schema_version": 1,
                "event_id": uuid.uuid4().hex,
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "trace_id": self.trace_id,
                "timestamp": now(),
                "event_type": "debug_content",
                "_input": {"question": str(question or "")[:10000]},
                "_output": {
                    "answer": str(answer or "")[:10000],
                    "verification": str(verification or "")[:10000],
                    "evidence": entries,
                    "evidence_total": len(evidence) if isinstance(evidence, list) else 0,
                    "termination_reason": str(termination_reason or "")[:80],
                    "error": str(error or "")[:80],
                },
            }
            if re.fullmatch(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", self.task_id):
                payload["task_id"] = self.task_id.lower()
            self._queue.put_nowait(payload)
        except queue.Full:
            self.dropped += 1
        except Exception:
            self.dropped += 1
            log.warning("observability_content_capture_failed")

    def close(self):
        if not self.active:
            return
        self.emit(
            "task_end",
            outcome="incomplete"
            if self.dropped
            else "unknown"
            if self._queue is not None
            else "complete",
        )
