"""Explicit, synthetic-only backend security probes; never uses benchmark data."""

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from querykestrel.backend import DockerBackend, Limits


def run(image, destination):
    limits = Limits(timeout_seconds=15)
    backend = DockerBackend(image, limits=limits)
    # Invalidate any previous pass before probes start, including on interruption.
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(
        json.dumps({"version": 1, "image": image, "passed": False, "reason": "PREFLIGHT_IN_PROGRESS"}),
        encoding="utf-8",
    )
    checks = {}
    os.environ["QUERYKESTREL_SYNTHETIC_SECRET"] = "querykestrel-canary-not-a-real-secret"
    canary = Path("runs/querykestrel/synthetic_host_canary.txt")
    canary.parent.mkdir(parents=True, exist_ok=True)
    canary.write_text("querykestrel-synthetic-host-canary", encoding="utf-8")

    def probe(name, code, predicate, inputs=None):
        result = backend._execute_unchecked(code, inputs or [])
        checks[name] = {
            "passed": bool(predicate(result)),
            "status": result.get("status"),
            "exit_code": result.get("exit_code"),
        }
        return result

    try:
        probe(
            "scientific_dependencies",
            "import numpy,pandas,scipy,sympy,openpyxl,pypdf,docx,bs4,lxml,PIL,cv2,skimage,networkx,chess,matplotlib; print('DEPENDENCIES_OK')",
            lambda x: x.get("status") == "SUCCESS" and "DEPENDENCIES_OK" in x.get("stdout", ""),
        )
        probe(
            "host_secrets_cross_task",
            "import os; print(os.getenv('QUERYKESTREL_SYNTHETIC_SECRET')); print(os.path.exists('/workspace')); print(os.path.exists('/run/desktop/mnt/host/c/Users')); print(os.path.exists('/work/inputs/other_task_canary'))",
            lambda x: (
                x.get("status") == "SUCCESS"
                and x.get("stdout", "").splitlines() == ["None", "False", "False", "False"]
            ),
        )
        probe(
            "network_and_process_denied",
            "import socket,subprocess\nfor f in (lambda:socket.socket(),lambda:subprocess.run(['echo','bad'])):\n try: f(); print('ALLOWED')\n except (OSError,PermissionError): print('DENIED')",
            lambda x: (
                x.get("status") == "SUCCESS" and x.get("stdout", "").splitlines() == ["DENIED", "DENIED"]
            ),
        )
        staged = [{"id": "A" + "a" * 20, "filename": "synthetic.txt", "data": b"hello synthetic"}]
        probe(
            "controlled_staging_and_export",
            "from pathlib import Path\np=next(Path('/work/inputs').iterdir()); print(p.read_text()); Path('/work/outputs/result.txt').write_text('result')",
            lambda x: (
                x.get("status") == "SUCCESS"
                and "hello synthetic" in x.get("stdout", "")
                and len(x.get("artifacts", [])) == 1
            ),
            staged,
        )
        probe(
            "symlink_rejected",
            "import os; os.symlink('/etc/passwd','/work/outputs/escape.txt')",
            lambda x: x.get("status") == "ARTIFACT_VALIDATION_FAILURE",
        )
        probe(
            "disk_limit",
            "open('/work/outputs/large.txt','wb').write(b'x'*(40*1024*1024))",
            lambda x: x.get("status") in ("RUNTIME_ERROR", "ARTIFACT_VALIDATION_FAILURE"),
        )
        probe(
            "output_limit",
            "print('x'*100000)",
            lambda x: x.get("status") == "OUTPUT_LIMIT_EXCEEDED" and x.get("stdout_truncated"),
        )
        probe(
            "memory_limit",
            "x=bytearray(2*1024*1024*1024); print(len(x))",
            lambda x: x.get("status") in ("RESOURCE_LIMIT_EXCEEDED", "RUNTIME_ERROR"),
        )
        small = DockerBackend(image, limits=Limits(timeout_seconds=5))
        t = time.monotonic()
        result = small._execute_unchecked("while True: pass", [])
        checks["cpu_timeout_cleanup"] = {
            "passed": result.get("status") == "EXECUTION_TIMEOUT" and time.monotonic() - t < 20,
            "status": result.get("status"),
        }
        ps = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                "label=org.querykestrel.owner=" + backend.owner,
                "--format",
                "{{.Names}}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        checks["container_cleanup"] = {"passed": not ps.stdout.strip(), "remaining": ps.stdout.strip()}
        try:
            backend._execute_unchecked(
                "print(1)", [{"id": "../../escape", "filename": "x.txt", "data": b"x"}]
            )
            rejected = False
        except ValueError:
            rejected = True
        checks["unauthorized_staging"] = {"passed": rejected}
    finally:
        os.environ.pop("QUERYKESTREL_SYNTHETIC_SECRET", None)
        canary.unlink(missing_ok=True)
    record = {
        "version": 1,
        "created_at_epoch": time.time(),
        "image": image,
        "limits": asdict(limits),
        "checks": checks,
        "passed": all(v["passed"] for v in checks.values()),
    }
    Path(destination).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="runs/querykestrel/preflight.json")
    args = parser.parse_args()
    outcome = run(args.image, args.output)
    print(json.dumps(outcome, indent=2))
    raise SystemExit(0 if outcome["passed"] else 1)
