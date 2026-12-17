"""Docker execution boundary. An absent or invalid preflight always disables execution."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass

from querykestrel.workspace import validate_bytes


@dataclass(frozen=True)
class Limits:
    timeout_seconds: int = 25
    memory_mb: int = 768
    cpu_limit: float = 1.0
    max_output_bytes: int = 32768
    max_artifact_bytes: int = 5242880
    max_workspace_bytes: int = 20971520
    network_enabled: bool = False

    def __post_init__(self):
        if (
            self.network_enabled
            or not 1 <= self.timeout_seconds <= 30
            or not 128 <= self.memory_mb <= 1024
            or not 0 < self.cpu_limit <= 2
            or not 1 <= self.max_output_bytes <= 65536
            or not 1 <= self.max_artifact_bytes <= 5242880
            or not 1 <= self.max_workspace_bytes <= 20971520
        ):
            raise ValueError("INVALID_SECURITY_LIMITS")


def validate_request(code, inputs):
    if (
        not isinstance(code, str)
        or not code.strip()
        or len(code.encode("utf-8")) > 65536
        or not isinstance(inputs, list)
        or len(inputs) > 40
    ):
        raise ValueError("INVALID_EXECUTION_REQUEST")
    total = 0
    for item in inputs:
        if not isinstance(item, dict) or not re.fullmatch(r"A[0-9a-f]{20}", item.get("id", "")):
            raise ValueError("INVALID_INPUT_REFERENCE")
        validate_bytes(item.get("filename"), item.get("data"))
        total += len(item["data"])
    if total > 20971520:
        raise ValueError("WORKSPACE_LIMIT")


class ExecutionBackend:
    def execute(self, code, inputs):
        raise NotImplementedError


class DockerBackend(ExecutionBackend):
    def __init__(self, image, verified_preflight=None, limits=None, owner=None):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ValueError("IMAGE_DIGEST_REQUIRED")
        self.image = image
        self.verified_preflight = verified_preflight
        self.limits = limits or Limits()
        self.owner = owner or uuid.uuid4().hex
        if not re.fullmatch(r"[0-9a-f]{32}", self.owner):
            raise ValueError("INVALID_OWNER")

    def build_command(self, name):
        l = self.limits
        return [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            name,
            "--label=org.querykestrel.owner=" + self.owner,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65532:65532",
            "--memory=" + str(l.memory_mb) + "m",
            "--memory-swap=" + str(l.memory_mb) + "m",
            "--cpus=" + str(l.cpu_limit),
            "--pids-limit=32",
            "--shm-size=16m",
            "--tmpfs=/work:rw,nosuid,nodev,noexec,size=32m,uid=65532,gid=65532,mode=700",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=16m,uid=65532,gid=65532,mode=700",
            "--pull=never",
            self.image,
        ]

    def check_preflight(self):
        # Fail closed until real isolation tests and image identity have been verified.
        required = {
            "scientific_dependencies",
            "host_secrets_cross_task",
            "network_and_process_denied",
            "controlled_staging_and_export",
            "symlink_rejected",
            "disk_limit",
            "output_limit",
            "memory_limit",
            "cpu_timeout_cleanup",
            "container_cleanup",
            "unauthorized_staging",
        }
        record = self.verified_preflight or {}
        created = record.get("created_at_epoch", 0)
        checks = record.get("checks", {})
        if (
            record.get("version") != 1
            or record.get("passed") is not True
            or record.get("image") != self.image
            or record.get("limits") != asdict(self.limits)
            or not isinstance(created, (int, float))
            or not 0 <= time.time() - created <= 86400
            or not isinstance(checks, dict)
            or not required.issubset(checks)
            or any(checks[x].get("passed") is not True for x in required)
        ):
            raise ValueError("PREFLIGHT_REQUIRED")

    def execute(self, code, inputs):
        validate_request(code, inputs)
        self.check_preflight()
        return self._execute_unchecked(code, inputs)

    def _execute_unchecked(self, code, inputs):
        validate_request(code, inputs)
        name = "querykestrel-" + uuid.uuid4().hex
        payload = {
            "code": code,
            "inputs": [
                {"id": x["id"], "filename": x["filename"], "data": base64.b64encode(x["data"]).decode()}
                for x in inputs
            ],
            "limits": asdict(self.limits),
        }
        started = time.monotonic()
        watchdog = None
        stop_watchdog = False
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            watchdog = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "querykestrel.watchdog",
                    self.owner,
                    str(os.getpid()),
                    str(self.limits.timeout_seconds + 15),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
                start_new_session=os.name != "nt",
            )
            p = subprocess.Popen(
                self.build_command(name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            captured = [bytearray(), bytearray()]
            overflow = threading.Event()

            def drain(pipe, out, maximum):
                while True:
                    chunk = pipe.read(65536)
                    if not chunk:
                        break
                    if len(out) + len(chunk) > maximum:
                        overflow.set()
                        p.kill()
                        break
                    out.extend(chunk)

            def feed():
                try:
                    p.stdin.write(json.dumps(payload).encode())
                    p.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass

            workers = [
                threading.Thread(
                    target=drain, args=(p.stdout, captured[0], 30 * 1024 * 1024), daemon=True
                ),
                threading.Thread(target=drain, args=(p.stderr, captured[1], 65536), daemon=True),
                threading.Thread(target=feed, daemon=True),
            ]
            for worker in workers:
                worker.start()
            p.wait(timeout=self.limits.timeout_seconds)
            for worker in workers:
                worker.join(timeout=2)
            p.stdout.close()
            p.stderr.close()
            if overflow.is_set():
                from querykestrel.watchdog import cleanup_owned

                cleanup_owned(self.owner)
                stop_watchdog = True
                return {"status": "OUTPUT_LIMIT_EXCEEDED"}
            if p.returncode == 0:
                stop_watchdog = True
            if p.returncode:
                return {
                    "status": "RESOURCE_LIMIT_EXCEEDED"
                    if p.returncode in (137, 143)
                    else "BACKEND_ERROR",
                    "exit_code": p.returncode,
                    "stderr": captured[1].decode(errors="replace")[:2000],
                }
            result = json.loads(captured[0])
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("artifacts"), list)
                or len(result["artifacts"]) > 40
            ):
                raise ValueError("BAD_CONTAINER_RESPONSE")
            total = 0
            for artifact in result["artifacts"]:
                data = base64.b64decode(artifact["data"], validate=True)
                validate_bytes(artifact["filename"], data)
                total += len(data)
                if len(data) > self.limits.max_artifact_bytes or total > self.limits.max_workspace_bytes:
                    raise ValueError("BAD_CONTAINER_ARTIFACT")
            if result.get("status") not in (
                "SUCCESS",
                "RUNTIME_ERROR",
                "SYNTAX_ERROR",
                "MISSING_DEPENDENCY",
                "OUTPUT_LIMIT_EXCEEDED",
                "ARTIFACT_VALIDATION_FAILURE",
            ):
                raise ValueError("BAD_CONTAINER_STATUS")
            result["duration_seconds"] = round(time.monotonic() - started, 3)
            result["code_hash"] = hashlib.sha256(code.encode()).hexdigest()
            return result
        except subprocess.TimeoutExpired:
            p.kill()
            from querykestrel.watchdog import cleanup_owned

            cleanup_owned(self.owner)
            stop_watchdog = True
            p.wait(timeout=5)
            for worker in workers:
                worker.join(timeout=2)
            p.stdout.close()
            p.stderr.close()
            return {
                "status": "EXECUTION_TIMEOUT",
                "duration_seconds": round(time.monotonic() - started, 3),
            }
        except (OSError, ValueError, subprocess.SubprocessError):
            return {"status": "BACKEND_UNAVAILABLE"}
        finally:
            if watchdog and stop_watchdog:
                try:
                    watchdog.terminate()
                    watchdog.wait(timeout=2)
                except (OSError, subprocess.SubprocessError):
                    pass
