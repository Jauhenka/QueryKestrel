"""Task-scoped, backend-independent computation and provenance."""

import base64
import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path

from querykestrel.backend import DockerBackend, Limits
from querykestrel.workspace import ArtifactStore


def configured_backend():
    if os.getenv("COMPUTATION_ENABLED", "false").lower() not in ("1", "true", "yes"):
        raise ValueError("COMPUTATION_DISABLED")
    if os.getenv("COMPUTATION_BACKEND", "docker") != "docker" or os.getenv(
        "COMPUTATION_NETWORK_ENABLED", "false"
    ).lower() not in ("0", "false", "no"):
        raise ValueError("INVALID_SECURITY_CONFIGURATION")
    image = os.getenv("COMPUTATION_IMAGE", "")
    limits = Limits(
        timeout_seconds=int(os.getenv("COMPUTATION_TIMEOUT_SECONDS", "15")),
        memory_mb=int(os.getenv("COMPUTATION_MEMORY_MB", "768")),
        cpu_limit=float(os.getenv("COMPUTATION_CPU_LIMIT", "1")),
        max_output_bytes=int(os.getenv("COMPUTATION_MAX_OUTPUT_BYTES", "32768")),
        max_artifact_bytes=int(os.getenv("COMPUTATION_MAX_ARTIFACT_BYTES", "5242880")),
        max_workspace_bytes=int(os.getenv("COMPUTATION_MAX_WORKSPACE_BYTES", "20971520")),
    )
    try:
        record = json.loads(Path("runs/querykestrel/preflight.json").read_text(encoding="utf-8"))
        result = subprocess.run(
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        if result.stdout.strip() != image:
            raise ValueError("IMAGE_ID_MISMATCH")
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError("COMPUTATION_PREFLIGHT_OR_DOCKER_UNAVAILABLE")
    backend = DockerBackend(image, record, limits)
    backend.check_preflight()
    return backend


class ComputationSession:
    def __init__(self, backend=None, max_calls=4):
        self.backend = backend or configured_backend()
        self.workspace = ArtifactStore()
        self.max_calls = max(1, min(int(max_calls), 8))
        self.calls = 0
        self.failed = set()
        self.records = []

    def stage_evidence(self, evidence_id, research, resolver, kind="text"):
        if evidence_id == "attachment":
            if not resolver:
                raise ValueError("INVALID_INPUT_REFERENCE")
            resolved = resolver.resolve()
            data = resolved.read_authorized()
            return self.workspace.stage(
                resolved.original_filename,
                data,
                "attachment",
                {
                    "source": resolved.provenance,
                    "media_type": resolved.media_type,
                    "content_hash": resolved.sha256,
                },
            )
        if not research:
            raise ValueError("INVALID_INPUT_REFERENCE")
        item = research.store.get(evidence_id)
        if not item or item.get("contamination_status") != "checked":
            raise ValueError("INVALID_INPUT_REFERENCE")
        provenance = {
            k: item.get(k)
            for k in (
                "id",
                "url",
                "retrieved_at",
                "content_hash",
                "source_content_hash",
                "limitations",
                "contamination_status",
            )
        }
        if kind == "text":
            data = item["text"].encode()
            name = evidence_id + ".txt"
        elif kind == "tables":
            data = json.dumps(item.get("structured", {}).get("tables", []), ensure_ascii=False).encode()
            name = evidence_id + ".json"
        elif kind == "original":
            source = research.raw_sources.get(evidence_id)
            if not source:
                raise ValueError("ORIGINAL_UNAVAILABLE")
            ctype, data, _ = source
            extension = next(
                (
                    ext
                    for typ, ext in [
                        ("spreadsheetml.sheet", ".xlsx"),
                        ("wordprocessingml.document", ".docx"),
                        ("pdf", ".pdf"),
                        ("json", ".json"),
                        ("csv", ".csv"),
                        ("html", ".html"),
                        ("text/plain", ".txt"),
                    ]
                    if typ in ctype
                ),
                None,
            )
            if not extension:
                raise ValueError("UNSUPPORTED_ARTIFACT_TYPE")
            name = evidence_id + extension
        else:
            raise ValueError("INVALID_ARTIFACT_KIND")
        return self.workspace.stage(name, data, "research", provenance)

    def execute(self, code, input_ids, available_seconds):
        if not isinstance(input_ids, list) or any(not isinstance(x, str) for x in input_ids):
            raise ValueError("INVALID_INPUT_REFERENCE")
        inputs = []
        meta = []
        for artifact_id in input_ids:
            data = self.workspace.get_bytes(artifact_id)
            item = self.workspace.items[artifact_id]
            inputs.append({"id": artifact_id, "filename": item["filename"], "data": data})
            meta.append({"id": artifact_id, "sha256": item["sha256"]})
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        request_hash = hashlib.sha256(
            (code_hash + json.dumps(meta, sort_keys=True)).encode()
        ).hexdigest()
        if request_hash in self.failed:
            return {"status": "DUPLICATE_FAILED_EXECUTION", "code_hash": code_hash}
        if self.calls >= self.max_calls:
            return {"status": "COMPUTATION_BUDGET_EXHAUSTED"}
        if available_seconds < getattr(getattr(self.backend, "limits", None), "timeout_seconds", 15) + 2:
            return {"status": "DEADLINE_RESERVE"}
        self.calls += 1
        result = self.backend.execute(code, inputs)
        outputs = []
        for a in result.pop("artifacts", []):
            try:
                outputs.append(
                    self.workspace.stage(
                        a["filename"],
                        base64.b64decode(a["data"], validate=True),
                        "generated",
                        {"code_hash": code_hash, "inputs": meta},
                    )
                )
            except (ValueError, KeyError):
                result["status"] = "ARTIFACT_VALIDATION_FAILURE"
        result.update(
            execution_id="X" + uuid.uuid4().hex[:16],
            backend="docker",
            image=self.backend.image,
            code_hash=code_hash,
            inputs=meta,
            artifacts=outputs,
        )
        if result.get("status") != "SUCCESS":
            self.failed.add(request_hash)
        self.records.append(result.copy())
        return result

    def close(self):
        self.workspace.close()
