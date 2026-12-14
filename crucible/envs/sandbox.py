"""Subprocess sandbox for executing untrusted model-written Python.

Isolation layers (defense in depth, not a security boundary on its own):
  * separate interpreter in isolated mode (``python -I``) inside a fresh temp dir
  * wall-clock timeout + (POSIX) CPU / memory rlimits, no core dumps
  * minimal environment variables
For production, run env workers inside containers / gVisor / Firecracker on top of this.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, List

_IS_POSIX = os.name == "posix"


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


# Sets rlimits in the child, then execs the real interpreter. Used instead of ``preexec_fn``, which can deadlock when
# the parent is multi-threaded (parallel rollouts, vLLM) and forces a slow fork of the large trainer process.
_LIMIT_EXEC = """
import os, resource as r, sys
r.setrlimit(r.RLIMIT_CPU, (5, 5))
r.setrlimit(r.RLIMIT_AS, (1 << 30, 1 << 30))
r.setrlimit(r.RLIMIT_CORE, (0, 0))
r.setrlimit(r.RLIMIT_NPROC, (64, 64))
os.execv(sys.executable, [sys.executable, "-I", sys.argv[1]])
"""


def run_python(code: str, timeout: float = 5.0) -> ExecResult:
    with tempfile.TemporaryDirectory(prefix="crucible_sbx_") as d:
        path = os.path.join(d, "main.py")
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(code)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "C:\\Windows")
        try:
            cmd = [sys.executable, "-I", "-S", "-c", _LIMIT_EXEC, path] if _IS_POSIX else [sys.executable, "-I", path]
            p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
            return ExecResult(p.stdout[-400_000:], p.stderr[-4000:], p.returncode, False)
        except subprocess.TimeoutExpired:
            return ExecResult("", "TimeoutExpired", -1, True)


# Runs after the candidate solution, in the same process, so the candidate can read and replace everything here. That is
# why it only holds the expressions to evaluate and never the expected values: the parent process compares. A candidate
# that forges this output still has to know the right values, which is the same as solving the task.
_RUNNER = """
def __plain(x, depth=0):
    if depth > 50:
        raise ValueError("result is nested too deeply")
    if isinstance(x, dict):
        return {__plain(k, depth + 1): __plain(v, depth + 1) for k, v in x.items()}
    for kind in (tuple, set, frozenset, list):
        if isinstance(x, kind):
            return kind(__plain(v, depth + 1) for v in x)
    if type(x).__name__ in ("deque", "dict_keys", "dict_values", "range", "generator"):
        return "<" + type(x).__name__ + ">"
    return x

import json as __j
__results = []
for __i, __expr in enumerate(__TESTS):
    try:
        __results.append({"i": __i, "value": repr(__plain(eval(__expr)))[:20000]})
    except BaseException as __e:
        __results.append({"i": __i, "raised": (type(__e).__name__ + ": " + str(__e))[:200]})
print("__NONCE__" + __j.dumps(__results))
"""


def _equals(value: str, expected: Any) -> bool:
    """Compare a printed result with the expected value. Only plain data can match: an object that claims to equal
    everything prints as something that is not a literal."""
    try:
        return bool(ast.literal_eval(value) == expected)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def run_tests(solution: str, tests: List[tuple], nonce: str, timeout: float = 5.0) -> dict:
    """Run ``(expression, expected)`` tests against ``solution``. Returns pass stats + per-test details."""
    failed = {"passed": 0, "total": len(tests), "details": []}
    if "\x00" in solution:
        return {**failed, "error": "source code contains a NUL character"}
    program = solution + "\n\n__TESTS = " + repr([expr for expr, _ in tests]) + "\n" + _RUNNER.replace("__NONCE__", nonce)
    res = run_python(program, timeout=timeout)
    for line in reversed(res.stdout.splitlines()):
        if line.startswith(nonce):
            try:
                found = {int(r["i"]): r for r in json.loads(line[len(nonce):])}
            except (ValueError, TypeError, KeyError, RecursionError):
                break  # the candidate printed this line itself
            details = []
            for i, (expr, expected) in enumerate(tests):
                r = found.get(i, {"raised": "no result"})
                value = r.get("value")
                details.append({"i": i, "ok": isinstance(value, str) and _equals(value, expected), "expr": expr,
                                "got": str(value if value is not None else r.get("raised"))[:200]})
            return {"passed": sum(d["ok"] for d in details), "total": len(tests), "details": details, "error": None}
    err = "timeout" if res.timed_out else (res.stderr.strip().splitlines() or ["no output"])[-1]
    return {**failed, "error": err}
