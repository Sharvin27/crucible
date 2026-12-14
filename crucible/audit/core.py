"""Building blocks of the audit: loading an environment, playing scripted episodes, and recording what was found."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from crucible.envs.base import ANSWER_RE, Env, list_envs, make

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
SEVERITY = {PASS: 0, SKIP: 1, WARN: 2, FAIL: 3}


class AuditError(Exception):
    """The audit cannot run at all: unknown environment, reset() fails, a helper method of the environment raises."""


@dataclass
class AuditConfig:
    difficulties: Sequence[int] = (1, 2, 3)
    tasks: int = 20  # graded tasks per split and difficulty; five times as many are compared without grading
    seed: int = 0  # first task seed
    workers: int = 8  # episodes graded in parallel when the grader is slow (it waits for a sandbox or a server)
    step_limit: float = 10.0  # seconds one step() may take on hostile input before it counts as a hang


@dataclass(frozen=True)
class Task:
    seed: int
    split: str
    difficulty: int

    def __str__(self) -> str:
        return f"seed {self.seed}, {self.split}, difficulty {self.difficulty}"


@dataclass
class Outcome:
    """One finished episode. ``solved`` is what the trainer counts as success."""

    task: Task
    messages: List[str]
    observations: List[str] = field(default_factory=list)
    reward: float = 0.0
    solved: bool = False
    error: Optional[str] = None


@dataclass
class Finding:
    status: str
    message: str
    task: Optional[Task] = None
    messages: Optional[List[str]] = None  # what to send to the environment to see it again


@dataclass
class Check:
    name: str
    status: str
    summary: str
    findings: List[Finding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, name: str, ok: str, findings: List[Finding], **metrics: Any) -> "Check":
        """Worst finding decides the status; ``ok`` is the summary when there is none."""
        ranked = sorted(findings, key=lambda f: -SEVERITY[f.status])
        if not ranked:
            return cls(name, PASS, ok, [], metrics)
        more = f" (+{len(ranked) - 1} more)" if len(ranked) > 1 else ""
        return cls(name, ranked[0].status, ranked[0].message + more, ranked, metrics)


@dataclass
class Report:
    env: str
    config: AuditConfig
    checks: List[Check]
    seconds: float = 0.0

    @property
    def status(self) -> str:
        worst = max((c.status for c in self.checks), key=SEVERITY.__getitem__, default=PASS)
        return PASS if worst == SKIP else worst

    def check(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)

    def to_dict(self) -> Dict[str, Any]:
        return {"env": self.env, "status": self.status, "seconds": round(self.seconds, 1), **asdict(self)} | {
            "config": asdict(self.config) | {"difficulties": list(self.config.difficulties)}}


# ---- loading an environment -----------------------------------------------------------------------------------------
def load_env(spec: str) -> Callable[[], Env]:
    """Zero-argument factory for a registered name (``sql``), a file (``my_env.py:MyEnv``) or a module
    (``my_package.envs:MyEnv``). The part after the colon may also be a function that returns an environment."""
    if spec in list_envs():
        return lambda: make(spec)
    source, _, attr = spec.rpartition(":")
    if not attr.isidentifier():  # no class given, or the only colon belongs to a Windows drive letter
        source, attr = spec, ""
    if not source:
        raise AuditError(f"unknown environment {spec!r}. Use one of {', '.join(list_envs())}, or path/to/file.py:Class")
    module = _load_module(source)
    if attr:
        target = getattr(module, attr, None)
        if not callable(target):
            raise AuditError(f"{source} has no class or function named {attr!r}")
        return target
    found = [c for c in vars(module).values() if isinstance(c, type) and issubclass(c, Env)
             and c.__module__ == module.__name__ and not inspect.isabstract(c)]
    if len(found) != 1:
        names = ", ".join(f"{source}:{c.__name__}" for c in found) or "none found"
        raise AuditError(f"say which environment to use: {names}")
    return found[0]


def _load_module(source: str):
    try:
        if not source.endswith(".py"):
            if os.getcwd() not in sys.path:  # the installed `crucible` script does not add it
                sys.path.insert(0, os.getcwd())
            return importlib.import_module(source)
        path = os.path.abspath(source)
        if not os.path.isfile(path):
            raise AuditError(f"no such file: {source}")
        if os.path.dirname(path) not in sys.path:  # the file may import its neighbours, as a script could
            sys.path.insert(0, os.path.dirname(path))
        name = "audited_" + os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    except AuditError:
        raise
    except Exception as e:
        raise AuditError(f"cannot import {source}: {type(e).__name__}: {e}") from e


# ---- asking an environment about its own task -----------------------------------------------------------------------
def hook(env: Env, name: str, *args: Any) -> Any:
    """Call an optional audit method: the environment's own, else the one written for its built-in class, else None."""
    from crucible.audit.builtin import ADAPTERS

    fn = getattr(env, name, None)
    if not callable(fn):
        adapter = next((a for cls, a in ADAPTERS if isinstance(env, cls) and hasattr(a, name)), None)
        if adapter is None:
            return None
        fn = lambda *a: getattr(adapter, name)(env, *a)  # noqa: E731
    try:
        return fn(*args)
    except Exception as e:
        raise AuditError(f"{type(env).__name__}.{name}() raised {type(e).__name__}: {e}") from e


def to_text(value: Any) -> str:
    """A stored answer the way an agent would write it: 42.0 becomes "42", a list becomes "a, b, c"."""
    if isinstance(value, (list, tuple)):
        return ", ".join(map(to_text, value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def wrap(answer: str) -> str:
    return f"<answer>{answer}</answer>"


def unwrap(message: str) -> str:
    m = ANSWER_RE.search(message)
    return m.group(1) if m else message


def tool_call(name: str, **arguments: Any) -> str:
    return f'<tool>{json.dumps({"name": name, "arguments": arguments})}</tool>'


def reference(env: Env) -> Optional[List[str]]:
    """Messages that solve the current task, or None if the environment does not say. Looks for
    ``reference_actions()``, then ``reference_answer()``, then an attribute called ``gold``."""
    actions = hook(env, "reference_actions")
    if actions:
        return list(actions)
    answer = hook(env, "reference_answer")
    if answer is None:
        answer = getattr(env, "gold", None)
    return None if answer is None else [wrap(to_text(answer))]


# ---- playing episodes -----------------------------------------------------------------------------------------------
Script = Callable[[Env, str, Task], Optional[List[str]]]


def reset(env: Env, task: Task) -> str:
    try:
        return env.reset(seed=task.seed, split=task.split, difficulty=task.difficulty)
    except Exception as e:
        raise AuditError(f"reset() raised {type(e).__name__} on {task}: {e}") from e


def play(factory: Callable[[], Env], task: Task, script: Script, repeat: bool = False,
         on_ready: Callable[[], None] = lambda: None, max_steps: int = 50) -> Optional[Outcome]:
    """Play one episode in a new environment. ``script(env, prompt, task)`` returns the messages to send, or None if it
    does not apply to this task. With ``repeat`` the last message is sent again until the episode ends."""
    env = factory()
    try:
        messages = script(env, reset(env, task), task)
        if messages is None:
            return None
        out = Outcome(task, list(messages))
        on_ready()
        for i in range(max_steps if repeat else len(messages)):
            try:
                res = env.step(messages[min(i, len(messages) - 1)])
                out.reward += float(res.reward)
            except (Exception, SystemExit) as e:  # SystemExit: a grader that runs the answer inside this process
                out.error = f"{type(e).__name__}: {e}"[:300]
                return out
            out.observations.append(res.observation)
            if res.done:
                out.solved = bool(res.info.get("success", res.reward >= 1.0))
                break
        if not math.isfinite(out.reward):
            out.error = f"reward is {out.reward}"
        return out
    finally:
        env.close()


def fingerprint(env: Env, task: Task, graded: bool = True) -> Dict[str, Any]:
    """Everything that has to be the same each time this task is built."""

    def send(messages: List[str]) -> List[Any]:
        out = []
        for m in messages:
            try:
                res = env.step(m)
            except Exception as e:
                return out + [type(e).__name__]
            out.append([res.observation, res.reward])
            if res.done:
                break
        return out

    prompt = reset(env, task)
    solution = reference(env)
    free = [t.name for t in env.tools() if not t.parameters] if hasattr(env, "tools") else []
    out: Dict[str, Any] = {"task text": prompt, "system prompt": env.system_prompt(), "reference answer": solution,
                           "tool output": send([tool_call(name) for name in free])}
    if graded:
        reset(env, task)
        out["reward for a wrong answer"] = send([wrap("audit")])
        reset(env, task)
        out["reward for the reference answer"] = send(solution or [])
    return out
