"""Which wrong method is behind a model's mistakes?

    crucible diagnose results/eval.json

Replays every failed task of an evaluation and compares the model's answer with the answer each known habit gives on that
task. A match means that the wrong method explains the mistake exactly, down to the number; it does not prove that the
model used it, so read a few of the episodes as well.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from crucible.audit.core import hook, load_env, unwrap
from crucible.envs.base import ANSWER_RE, list_envs


@dataclass
class EnvDiagnosis:
    env: str
    attempts: int = 0
    failed: int = 0
    no_answer: int = 0
    habits: Counter = field(default_factory=Counter)  # habit -> failed attempts it explains
    affected: Counter = field(default_factory=Counter)  # habit -> attempts on tasks where it gives a wrong answer
    examples: Dict[str, int] = field(default_factory=dict)  # habit -> task seed
    skipped: int = 0  # attempts whose recorded right answer differs from this machine's task: other data, other task

    @property
    def unexplained(self) -> int:
        return self.failed - self.no_answer - sum(self.habits.values())


def final_answer(trajectory: Dict[str, Any]) -> Optional[str]:
    said = [m["content"] for m in trajectory["messages"] if m["role"] == "assistant"]
    return unwrap(said[-1]) if said and ANSWER_RE.search(said[-1]) else None


def diagnose(results: Dict[str, Any]) -> List[EnvDiagnosis]:
    by_task = defaultdict(list)
    for t in results["trajectories"]:
        by_task[t["task"]["env"], t["task"]["difficulty"], t["task"]["split"], t["task"]["seed"]].append(t)
    out: Dict[str, EnvDiagnosis] = {}
    envs = {name: load_env(name)() for name in {key[0] for key in by_task} if name in list_envs()}
    for (name, difficulty, split, seed), attempts in by_task.items():
        if name not in envs:
            continue
        env, d = envs[name], out.setdefault(name, EnvDiagnosis(name))
        env.reset(seed=seed, split=split, difficulty=difficulty)
        # The same seed can be another task when the data was built elsewhere (other SQLite, other audit run).
        recorded = {str(t.get("info", {}).get("gold")) for t in attempts if "gold" in t.get("info", {})}
        if recorded and getattr(env, "gold", None) is not None and not any(same(g, str(env.gold)) for g in recorded):
            d.skipped += len(attempts)
            continue
        # A habit that happens to be right on this task cannot explain a mistake.
        habits = {k: v for k, v in (hook(env, "habits") or {}).items() if not env.grade(v)[1]["success"]}
        for t in attempts:
            d.attempts += 1
            d.affected.update(habits.keys())
            if t["success"]:
                continue
            d.failed += 1
            answer = final_answer(t)
            if answer is None:
                d.no_answer += 1
                continue
            match = next((k for k, v in habits.items() if same(answer, v)), None)
            if match:
                d.habits[match] += 1
                d.examples.setdefault(match, seed)
    for env in envs.values():
        env.close()
    return list(out.values())


def same(answer: str, other: str) -> bool:
    try:
        return abs(float(answer.replace(",", "").strip("$% ")) - float(other)) <= 0.01
    except ValueError:
        return " ".join(answer.lower().split()) == " ".join(other.lower().split())


def render(path: str, rows: List[EnvDiagnosis]) -> str:
    lines = [f"Mistakes in {path}"]
    for d in rows:
        lines += ["", f"  {d.env}: {d.failed} of {d.attempts} attempts failed"]
        for habit, n in d.habits.most_common():
            lines.append(f"    {n:>5}  {habit} (it is wrong on {d.affected[habit]} attempts; example: seed {d.examples[habit]})")
        if d.no_answer:
            lines.append(f"    {d.no_answer:>5}  gave no answer")
        if d.unexplained:
            lines.append(f"    {d.unexplained:>5}  no known habit")
        if d.skipped:
            lines.append(f"    {d.skipped:>5}  attempts skipped: their task is not the same here (data built elsewhere?)")
    return "\n".join(lines)


def to_dict(rows: List[EnvDiagnosis]) -> List[Dict[str, Any]]:
    return [{"env": d.env, "attempts": d.attempts, "failed": d.failed, "no_answer": d.no_answer,
             "habits": dict(d.habits), "affected": dict(d.affected), "examples": d.examples,
             "unexplained": d.unexplained, "skipped": d.skipped} for d in rows]


def diagnose_file(path: str) -> List[EnvDiagnosis]:
    with open(path, encoding="utf-8") as f:
        return diagnose(json.load(f))
