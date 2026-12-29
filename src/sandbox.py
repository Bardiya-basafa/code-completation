"""Run untrusted, model-generated Python in a separate process with a timeout.

Best-effort isolation (NOT a security boundary): fresh interpreter in isolated
mode (-I), throw-away temp working dir, scrubbed environment, its own process
group (killed on timeout), POSIX resource limits (address space, CPU, file
size, no core dumps), and a guard prelude that disables destructive os/shutil/
subprocess functions. Run evaluations inside a disposable VM/container
(Colab/Kaggle runtimes qualify) and never on a machine with secrets.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from typing import Dict

GUARD_PRELUDE = r'''
def __tinycode_guard():
    import builtins, faulthandler, os, shutil, subprocess, sys
    faulthandler.disable()
    for name in ["kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid",
                 "fork", "forkpty", "killpg", "rename", "renames", "truncate", "replace", "unlink",
                 "fchmod", "fchown", "chmod", "chown", "chroot", "lchown", "getcwd", "chdir"]:
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    subprocess.Popen = None
    builtins.help = None
    for mod in ["ipdb", "joblib", "resource", "psutil", "tkinter"]:
        sys.modules[mod] = None
__tinycode_guard()
del __tinycode_guard
'''


def _limits(memory_mb: int, cpu_seconds: int):
    def apply():
        try:
            import resource

            mem = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:  # noqa: BLE001
            pass

    return apply


def run_program(code: str, timeout: float = 5.0, memory_mb: int = 1024, guard: bool = True) -> Dict[str, str]:
    """Execute ``code``; returns {"status": passed|failed|timeout, "detail": <stderr tail>}."""
    with tempfile.TemporaryDirectory(prefix="tinycode_exec_") as tmp:
        path = os.path.join(tmp, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            if guard:
                f.write(GUARD_PRELUDE + "\n")
            f.write(code)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp, "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        posix = os.name == "posix"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", path],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=posix,
            preexec_fn=_limits(memory_mb, int(timeout) + 1) if posix else None,
        )
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if posix:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            return {"status": "timeout", "detail": f"exceeded {timeout}s"}
        detail = (err or b"").decode("utf-8", "replace")[-500:]
        return {"status": "passed" if proc.returncode == 0 else "failed", "detail": detail}
