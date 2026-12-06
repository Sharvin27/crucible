"""Subprocess sandbox for executing untrusted model-written Python.

Isolation layers (defense in depth, not a security boundary on its own):
  * separate interpreter in isolated mode (``python -I``) inside a fresh temp dir
  * wall-clock timeout + (POSIX) CPU / memory rlimits, no core dumps
  * minimal environment variables
For production, run env workers inside containers / gVisor / Firecracker on top of this.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List

_IS_POSIX = os.name == "posix"


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


def _limits():  # pragma: no cover - only runs in the child on POSIX
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def run_python(code: str, timeout: float = 5.0) -> ExecResult:
    with tempfile.TemporaryDirectory(prefix="crucible_sbx_") as d:
        path = os.path.join(d, "main.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "C:\\Windows")
        try:
            p = subprocess.run(
                [sys.executable, "-I", path], cwd=d, env=env, capture_output=True, text=True,
                timeout=timeout, preexec_fn=_limits if _IS_POSIX else None,
            )
            return ExecResult(p.stdout[-4000:], p.stderr[-4000:], p.returncode, False)
        except subprocess.TimeoutExpired:
            return ExecResult("", "TimeoutExpired", -1, True)


# Test runner injected after the candidate solution. Prints one JSON line per test, prefixed by a nonce so the
# candidate cannot forge results by printing fake lines (it never sees the nonce).
_RUNNER = """
import json as __j
__results = []
for __i, (__expr, __expected) in enumerate(__TESTS):
    try:
        __got = eval(__expr)
        __ok = __got == __expected
        __results.append({"i": __i, "ok": bool(__ok), "expr": __expr, "got": repr(__got)[:200]})
    except BaseException as __e:
        __results.append({"i": __i, "ok": False, "expr": __expr, "got": type(__e).__name__ + ": " + str(__e)[:200]})
print("__NONCE__" + __j.dumps(__results))
"""


def run_tests(solution: str, tests: List[tuple], nonce: str, timeout: float = 5.0) -> dict:
    """Run ``(expression, expected)`` tests against ``solution``. Returns pass stats + per-test details."""
    program = solution + "\n\n__TESTS = " + repr(tests) + "\n" + _RUNNER.replace("__NONCE__", nonce)
    res = run_python(program, timeout=timeout)
    for line in reversed(res.stdout.splitlines()):
        if line.startswith(nonce):
            details = json.loads(line[len(nonce):])
            passed = sum(d["ok"] for d in details)
            return {"passed": passed, "total": len(tests), "details": details, "error": None}
    err = "timeout" if res.timed_out else (res.stderr.strip().splitlines() or ["no output"])[-1]
    return {"passed": 0, "total": len(tests), "details": [], "error": err}
