"""Second Python process for the audit. It answers two questions the first process cannot: is a task the same under another
hash seed, and does one step() come back within the time limit (a hung step can only be stopped by killing its process).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any, Dict, Optional, Sequence

from crucible.audit.core import AuditError, Task, fingerprint, load_env, play

READY, RESULT = "@@audit-ready@@", "@@audit-result@@"
START_LIMIT = 120.0  # seconds for imports and reset()


def call(spec: str, job: Dict[str, Any], limit: Optional[float] = None, hash_seed: int = 1) -> Dict[str, Any]:
    """Run one job. The answer is the job's own result, or {"hang": True}, or {"error": ...}. ``limit`` counts from the
    moment the task is ready, so slow imports do not look like a hang."""
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    proc = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "crucible.audit.worker"], env=env, encoding="utf-8",
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    expired = threading.Event()

    def stop() -> None:
        expired.set()
        proc.kill()

    timers = [threading.Timer(START_LIMIT, stop)]
    timers[0].start()
    result: Dict[str, Any] = {}
    with proc:
        try:
            proc.stdin.write(json.dumps({"spec": spec, **job}))
            proc.stdin.close()
            for line in proc.stdout:
                if line.startswith(READY) and limit:
                    timers.append(threading.Timer(limit, stop))
                    timers[-1].start()
                elif line.startswith(RESULT):
                    result = json.loads(line[len(RESULT):])
        except OSError:
            pass  # the process died early; the exit code below says so
        finally:
            for t in timers:
                t.cancel()
    if result:
        return result
    return {"hang": True} if expired.is_set() else {"error": f"the process died with exit code {proc.returncode}"}


def fingerprints(spec: str, tasks: Sequence[Task], graded: int, hash_seed: int) -> Any:
    out = call(spec, {"tasks": [(t.seed, t.split, t.difficulty) for t in tasks], "graded": graded}, hash_seed=hash_seed)
    if "prints" not in out:
        raise AuditError(f"cannot rebuild tasks in a new process: {out.get('error', 'no answer')}")
    return out["prints"]


def run(job: Dict[str, Any]) -> Dict[str, Any]:
    factory = load_env(job["spec"])
    if "message" in job:
        out = play(factory, Task(*job["task"]), lambda *_: [job["message"]],
                   on_ready=lambda: print("\n" + READY, flush=True))
        return {"reward": out.reward, "solved": out.solved, "error": out.error}
    env = factory()
    return {"prints": [fingerprint(env, Task(*t), i < job["graded"]) for i, t in enumerate(job["tasks"])]}


def main() -> None:
    job = json.load(sys.stdin)
    try:
        result = run(job)
    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}"}
    print("\n" + RESULT + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
