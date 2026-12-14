"""Core environment abstractions for multi-turn, tool-using LLM agents.

Protocol (model-facing):
    * call a tool:      <tool>{"name": "run_sql", "arguments": {"query": "SELECT 1"}}</tool>
    * finish the task:  <answer>42</answer>

Every environment is procedurally generated and fully determined by ``(seed, split, difficulty)``,
so we get an unbounded stream of training tasks plus a disjoint, reproducible held-out test split.
Rewards are *verifiable*: computed by executing code / SQL / math, never by another model.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# Seeds for the test split are offset so train and test tasks never collide.
TEST_SEED_OFFSET = 10_000_000

TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)  # JSON schema "properties"

    def render(self) -> str:
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in self.parameters.items())
        return f"- {self.name}({args}): {self.description}"


@dataclass
class Action:
    kind: str  # "tool" | "answer" | "invalid"
    name: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    content: Optional[str] = None
    error: Optional[str] = None


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_action(text: str) -> Action:
    """Parse raw model output into an Action. The *first* complete tag wins."""
    tool_m = TOOL_RE.search(text)
    ans_m = ANSWER_RE.search(text)
    if tool_m and (not ans_m or tool_m.start() < ans_m.start()):
        raw = tool_m.group(1).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as e:
            return Action(kind="invalid", error=f"tool call is not valid JSON: {e.msg}")
        except RecursionError:  # a policy stuck in repetition can emit thousands of brackets
            return Action(kind="invalid", error="tool call is nested too deeply")
        if not isinstance(payload, dict) or "name" not in payload:
            return Action(kind="invalid", error='tool call must be a JSON object with a "name" field')
        args = payload.get("arguments", {}) or {}
        if not isinstance(args, dict):
            return Action(kind="invalid", error='"arguments" must be a JSON object')
        return Action(kind="tool", name=str(payload["name"]), arguments=args)
    if ans_m:
        return Action(kind="answer", content=ans_m.group(1).strip())
    return Action(kind="invalid", error="no <tool>...</tool> or <answer>...</answer> tag found")


class Env(ABC):
    """Minimal text-in / text-out environment interface (gym-like)."""

    name: str = "env"
    max_turns: int = 8

    @abstractmethod
    def reset(self, seed: int = 0, split: str = "train", difficulty: int = 1) -> str:
        """Start a new episode and return the first user-facing observation (the task)."""

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Consume raw model text, return observation/reward/done."""

    def system_prompt(self) -> str:
        return ""

    def close(self) -> None:  # noqa: B027  # pragma: no cover - default no-op
        pass

    @staticmethod
    def resolve_seed(seed: int, split: str) -> int:
        if split not in ("train", "test"):
            raise ValueError(f"unknown split {split!r}")
        return seed + (TEST_SEED_OFFSET if split == "test" else 0)


class ToolEnv(Env):
    """Base class for tool-using environments.

    Subclasses implement:
        * ``_generate_task(rng, difficulty) -> str``   build task state, return task text
        * ``tools() -> list[ToolSpec]``
        * ``call_tool(name, args) -> str``
        * ``grade(answer) -> (reward in [0, 1], info)``
    The base class handles parsing, turn limits, format penalties and bookkeeping.
    """

    format_penalty: float = 0.1  # subtracted from final reward per malformed turn (capped)
    instructions: str = ""

    def __init__(self, max_turns: Optional[int] = None):
        if max_turns is not None:
            self.max_turns = max_turns
        self.turn = 0
        self.done = True
        self.invalid_turns = 0
        self.tool_calls: List[Dict[str, Any]] = []
        self.seed = 0
        self.split = "train"
        self.difficulty = 1
        self._task_text = ""

    # ---- subclass API -------------------------------------------------------------------------
    @abstractmethod
    def _generate_task(self, seed: int, difficulty: int) -> str: ...

    @abstractmethod
    def tools(self) -> List[ToolSpec]: ...

    @abstractmethod
    def call_tool(self, name: str, args: Dict[str, Any]) -> str: ...

    @abstractmethod
    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]: ...

    # ---- Env API ------------------------------------------------------------------------------
    def system_prompt(self) -> str:
        tools = "\n".join(t.render() for t in self.tools())
        return (
            f"{self.instructions.strip()}\n\n"
            f"You can call these tools:\n{tools}\n\n"
            "To call a tool, reply with exactly one block:\n"
            '<tool>{"name": "<tool_name>", "arguments": {...}}</tool>\n'
            "When you are confident, reply with your final answer:\n"
            "<answer>...</answer>\n"
            f"You have at most {self.max_turns} turns. Think briefly before acting."
        )

    def reset(self, seed: int = 0, split: str = "train", difficulty: int = 1) -> str:
        self.seed, self.split, self.difficulty = seed, split, difficulty
        self.turn = 0
        self.done = False
        self.invalid_turns = 0
        self.tool_calls = []
        self._task_text = self._generate_task(self.resolve_seed(seed, split), difficulty)
        return self._task_text

    def step(self, action: str) -> StepResult:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        self.turn += 1
        act = parse_action(action)
        base_info: Dict[str, Any] = {"turn": self.turn, "action_kind": act.kind}

        if act.kind == "answer":
            reward, info = self.grade(act.content or "")
            return self._finish(reward, {**base_info, **info, "answer": act.content})

        if act.kind == "tool":
            valid = {t.name for t in self.tools()}
            if act.name not in valid:
                self.invalid_turns += 1
                obs = f"Error: unknown tool {act.name!r}. Valid tools: {sorted(valid)}"
            else:
                try:
                    obs = self.call_tool(act.name, act.arguments)
                except Exception as e:  # tool errors are observations, not crashes
                    obs = f"Error: {type(e).__name__}: {e}"
                self.tool_calls.append({"name": act.name, "arguments": act.arguments})
        else:
            self.invalid_turns += 1
            obs = f"Format error: {act.error}. Use <tool>{{...}}</tool> or <answer>...</answer>."

        if self.turn >= self.max_turns:
            return self._finish(0.0, {**base_info, "truncated": True, "success": False})
        return StepResult(observation=obs, reward=0.0, done=False, info=base_info)

    def _finish(self, reward: float, info: Dict[str, Any]) -> StepResult:
        self.done = True
        penalty = min(0.5, self.format_penalty * self.invalid_turns)
        final = max(0.0, reward - penalty) if reward > 0 else reward
        info = {
            **info,
            "raw_reward": reward,
            "format_penalty": penalty,
            "invalid_turns": self.invalid_turns,
            "num_tool_calls": len(self.tool_calls),
            "tool_calls": list(self.tool_calls),
        }
        info.setdefault("success", reward >= 1.0)
        return StepResult(observation="Episode finished.", reward=float(final), done=True, info=info)


# ---- registry ---------------------------------------------------------------------------------
_REGISTRY: Dict[str, Callable[..., Env]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def make(name: str, **kwargs) -> Env:
    _ensure_builtin()
    if name not in _REGISTRY:
        raise KeyError(f"unknown env {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def describe(env: Env) -> str:
    """First line of the env class docstring, falling back to its module docstring."""
    import sys

    doc = type(env).__doc__ or sys.modules[type(env).__module__].__doc__ or ""
    lines = [ln for ln in doc.strip().splitlines() if ln.strip()]
    return lines[0].strip() if lines else ""


def list_envs() -> List[str]:
    _ensure_builtin()
    return sorted(_REGISTRY)


def _ensure_builtin() -> None:
    # Import side effects register the built-in environments.
    from crucible.envs import code_env, market_env, math_env, sql_env  # noqa: F401
    if os.environ.get("CRUCIBLE_BIRD_DIR"):  # an outside benchmark that has to be downloaded first
        from crucible.envs import bird_env  # noqa: F401
