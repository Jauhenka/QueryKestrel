"""Remove only containers bearing one random execution owner's label."""

import argparse
import os
import re
import subprocess
import time


def cleanup_owned(owner):
    if not re.fullmatch(r"[0-9a-f]{32}", owner):
        raise ValueError("INVALID_OWNER")
    result = subprocess.run(
        [
            "docker",
            "ps",
            "-a",
            "--no-trunc",
            "--filter",
            "label=org.querykestrel.owner=" + owner,
            "--format",
            "{{.ID}}",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    ids = [
        line.strip()
        for line in result.stdout.splitlines()
        if re.fullmatch(r"[0-9a-f]{64}", line.strip())
    ]
    if ids:
        subprocess.run(
            ["docker", "rm", "-f", *ids], capture_output=True, text=True, timeout=15, check=False
        )
    return len(ids)


def watch(owner, pid, lifetime):
    deadline = time.monotonic() + max(1, min(lifetime, 120))
    handle = None
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x100000, False, pid)
    try:
        while time.monotonic() < deadline:
            if os.name == "nt":
                # A missing handle is treated conservatively: wait for the lifetime bound.
                if handle and kernel.WaitForSingleObject(handle, 500) == 0:
                    break
                if not handle:
                    time.sleep(0.5)
            else:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                except PermissionError:
                    pass
                time.sleep(0.5)
        cleanup_owned(owner)
    finally:
        if handle:
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("owner")
    parser.add_argument("pid", type=int)
    parser.add_argument("lifetime", type=int)
    args = parser.parse_args()
    watch(args.owner, args.pid, args.lifetime)
