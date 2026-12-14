"""Read-only view of the evaluation files that ``crucible eval`` writes to ``results/*.json``.

Scores and intervals come from each file's ``summary``. Everything else (tasks, rewards, tool calls, format errors, how
an attempt ended) is counted from its ``trajectories``.

Only files directly inside the results folder are visible. An id is looked up in the folder listing and never joined
into a path, so a request cannot reach any other file. Sub-folders are ignored on purpose: ``old_overlapping_test``
holds scores from a test split that overlapped the training tasks.
"""

from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from crucible.envs.base import parse_action

ROOT = Path(__file__).resolve().parents[2]

# File name part -> (label, short label, what the model went through), in pipeline order.
RECIPES = {
    "base": ("Base model", "Base", "As released, before any training here"),
    "sft": ("SFT", "SFT", "Fine-tuned on verified solutions"),
    "grpo": ("SFT + GRPO", "GRPO", "SFT, then reinforcement learning"),
    "drgrpo": ("SFT + Dr. GRPO", "Dr. GRPO", "GRPO variant without length or std normalisation"),
    "nosft": ("GRPO without SFT", "GRPO, no SFT", "Reinforcement learning straight from the base model"),
}
RL_RECIPES = ("grpo", "drgrpo", "nosft")

# Evaluations the project plans to have. One without a file is listed as missing; other files appear by themselves.
PLANNED = ("qwen35_2b_base", "qwen35_2b_sft", "qwen35_2b_grpo38", "qwen35_2b_grpo_seed1", "qwen35_2b_grpo_drgrpo",
           "qwen35_2b_grpo_nosft", "qwen35_9b_base", "qwen35_9b_sft", "qwen35_9b_grpo")

# Per attempt, averaged over an environment. clean_format = no malformed turn; flagged = reward-hacking detector fired.
BEHAVIOUR = ("reward", "turns", "tool_calls", "clean_format", "flagged")
ENV_ORDER = ("sql", "code", "math", "market")

TaskKey = Tuple[str, int, int, str]  # env, difficulty, seed, split


class NotFound(LookupError):
    """No such result file or task."""


def results_dir() -> Path:
    return Path(os.environ.get("CRUCIBLE_RESULTS_DIR") or ROOT / "results")


def files() -> Dict[str, Path]:
    """Result id (file name without .json) -> file, for files that really live in the results folder."""
    root = results_dir().resolve()
    if not root.is_dir():
        return {}
    return {p.stem: p for p in sorted(root.glob("*.json")) if p.is_file() and p.resolve().parent == root}


def wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson interval, the same formula as ``crucible.eval.harness.wilson_ci`` (that module needs torch)."""
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# ---- names ----------------------------------------------------------------------------------------------------
def describe_name(stem: str) -> Dict[str, Any]:
    """``qwen35_2b_grpo_seed1_greedy`` -> family, recipe, seed, step and readable labels."""
    m = re.fullmatch(r"(.+)_(greedy|pass\d+)", stem)
    name, decoding = m.groups() if m else (stem, None)
    m = re.fullmatch(r"qwen(\d)(\d?)_(\d+(?:p\d+)?)b_(.+)", name)
    if m:
        family, rest = f"Qwen{m[1]}{'.' + m[2] if m[2] else ''}-{m[3].replace('p', '.')}B", m[4]
    else:
        family, rest = "Other models", name
    recipe: Optional[str] = None
    seed: Optional[int] = None
    step: Optional[int] = None
    extra: List[str] = []
    for part in rest.split("_"):
        if num := re.fullmatch(r"seed(\d+)", part):
            seed = int(num[1])
        elif num := re.fullmatch(r"(grpo|step)(\d+)", part):
            recipe, step = ("grpo" if num[1] == "grpo" else recipe), int(num[2])
        elif part in RECIPES:  # grpo_drgrpo, grpo_nosft: the last, more specific part wins
            recipe = part
        else:
            extra.append(part)
    if recipe in RL_RECIPES and seed is None:
        seed = 0  # GRPOConfig's default; only other seeds are spelled out in run names
    label, short, about = RECIPES.get(recipe or "", (rest.replace("_", " "), rest.replace("_", " "), ""))
    variant = " ".join(extra) if recipe else ""
    detail = [variant, f"seed {seed}" if seed is not None else "", f"checkpoint at step {step}" if step else ""]
    return {"name": name, "decoding": decoding, "family": family, "recipe": recipe, "variant": variant, "seed": seed,
            "step": step, "label": label, "about": about, "detail": ", ".join(d for d in detail if d),
            "short": " ".join(x for x in (short, variant, f"seed {seed}" if recipe == "grpo" else "") if x)}


def _order(m: Dict[str, Any]) -> Tuple:
    """Smaller models first, then pipeline order, then seed and step."""
    size = re.search(r"-([\d.]+)B$", m["family"])
    recipe = list(RECIPES).index(m["recipe"]) if m["recipe"] else len(RECIPES)
    return float(size[1]) if size else math.inf, m["family"], recipe, m["seed"] or 0, m["step"] or 0, m["id"]


# ---- files ----------------------------------------------------------------------------------------------------
def _cache_key(path: Path) -> Tuple[str, int, int]:
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size  # a rewritten file gets a new key, so nothing goes stale


@lru_cache(maxsize=4)
def _parse(path: str, mtime_ns: int, size: int) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict) or not data.get("trajectories"):
        raise ValueError("not an evaluation file: it needs a summary and trajectories")
    return data


def _num(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def _plain(obj: Any) -> Any:
    """Copy that is valid JSON: model output can contain NaN, which browsers refuse to parse."""
    return json.loads(json.dumps(obj, default=str), parse_constant=lambda _: None)


def _key(task: Dict[str, Any]) -> TaskKey:
    return task["env"], int(task["difficulty"]), int(task["seed"]), task.get("split", "")


def _question(traj: Dict[str, Any]) -> str:
    return next(m["content"] for m in traj["messages"] if m["role"] == "user")


def _facts(traj: Dict[str, Any]) -> Dict[str, Any]:
    """Values the environment fixed for this task. Attempts that disagree on one did not face the same task."""
    info = traj.get("info", {})
    facts = {k: info[k] for k in ("gold", "oracle_sharpe") if k in info}
    if traj["task"]["env"] == "code":  # the question names the function but not the bug, which view_code shows
        for said, reply in zip(traj["messages"], traj["messages"][1:]):
            if said["role"] == "assistant" and parse_action(said["content"]).name == "view_code":
                facts["code"] = reply["content"]
                break
    return facts


def _behaviour(traj: Dict[str, Any]) -> Dict[str, float]:
    """Counted from the conversation: the summary's format and tool numbers miss attempts that ran out of context, as
    those end without the environment's own counters."""
    tools = malformed = 0
    for i, m in enumerate(traj["messages"]):
        if m["role"] == "assistant":
            reply = traj["messages"][i + 1]["content"] if i + 1 < len(traj["messages"]) else ""
            kind = parse_action(m["content"]).kind
            bad = kind == "invalid" or reply.startswith("Observation:\nError: unknown tool")
            malformed += bad
            tools += kind == "tool" and not bad
    return {"reward": _num(traj["reward"]) or 0.0, "turns": traj["num_turns"], "tool_calls": tools,
            "clean_format": float(malformed == 0), "flagged": float(bool(traj.get("hack_flags")))}


def _ending(traj: Dict[str, Any]) -> str:
    """solved | wrong (it answered, but not correctly) | turns (no answer in time) | context (conversation too long)."""
    info = traj.get("info", {})
    if traj["success"]:
        return "solved"
    if info.get("reason") == "context_overflow":
        return "context"
    return "turns" if info.get("truncated") else "wrong"


@lru_cache(maxsize=64)
def _index(path: str, mtime_ns: int, size: int) -> Dict[str, Any]:
    """Everything the pages need from one file except the conversations themselves. ValueError if it cannot be read."""
    data = _parse(path, mtime_ns, size)
    try:
        return _build_index(Path(path).stem, data)
    except (LookupError, TypeError, AttributeError, StopIteration) as e:
        raise ValueError(f"unexpected file layout ({type(e).__name__}: {e})") from e


def _build_index(stem: str, data: Dict[str, Any]) -> Dict[str, Any]:
    summary, k = data["summary"], int(data.get("k", 1))
    tasks: Dict[TaskKey, Dict[str, Any]] = {}
    endings: Dict[str, Dict[str, int]] = {}
    samples: Dict[str, List[Dict[str, float]]] = {}
    for pos, t in enumerate(data["trajectories"]):
        env = t["task"]["env"]
        count = endings.setdefault(env, {"solved": 0, "wrong": 0, "turns": 0, "context": 0})
        count[_ending(t)] += 1
        samples.setdefault(env, []).append({"success": float(bool(t["success"])), **_behaviour(t)})
        tasks.setdefault(_key(t["task"]), {"pos": pos, "question": _question(t), "facts": _facts(t),
                                           "success": bool(t["success"]), "reward": _num(t["reward"]),
                                           "turns": t["num_turns"]})
    warnings = []
    envs: Dict[str, Dict[str, Any]] = {}
    for env in sorted(samples, key=lambda e: (ENV_ORDER.index(e) if e in ENV_ORDER else len(ENV_ORDER), e)):
        n = sum(key[0] == env for key in tasks)
        row: Dict[str, Any] = {m: sum(x[m] for x in samples[env]) / len(samples[env]) for m in ("success", *BEHAVIOUR)}
        stated = _num(summary.get(f"{env}/success"))
        if stated is not None and abs(stated - row["success"]) > 1e-6:
            warnings.append(f"{env}: the summary says {stated:.1%} but its attempts add up to {row['success']:.1%}")
        row["success"] = row["success"] if stated is None else stated
        lo, hi = _num(summary.get(f"{env}/success_lo")), _num(summary.get(f"{env}/success_hi"))
        row["lo"], row["hi"] = (lo, hi) if lo is not None and hi is not None else wilson_ci(row["success"], n)
        envs[env] = {"tasks": n, "endings": endings[env], **row}
    if any(key[3] != "test" for key in tasks):
        warnings.append("includes tasks that are not from the held-out test split")
    mean = _num(summary.get("mean/success"))
    mean = sum(e["success"] for e in envs.values()) / len(envs) if mean is None else mean
    lo, hi = wilson_ci(mean, len(tasks))
    model = {"id": stem, "status": "ready", **describe_name(stem), "difficulty": data.get("difficulty"), "k": k,
             "envs": envs, "overall": {"tasks": len(tasks), "success": mean, "lo": lo, "hi": hi}, "warnings": warnings}
    return {"model": model, "tasks": tasks}


def _load(result_id: str) -> Tuple[Dict[str, Any], Tuple[str, int, int]]:
    path = files().get(result_id)
    if path is None:
        raise NotFound(f"no result file named {result_id!r}")
    key = _cache_key(path)
    return _index(*key), key


# ---- model comparison -------------------------------------------------------------------------------------------
def _agree(x: Any, y: Any) -> bool:
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)  # the last digits can differ between machines
    return x == y


def _same_task(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return a["question"] == b["question"] and all(_agree(b["facts"].get(k, v), v) for k, v in a["facts"].items())


def _different_envs(a: Dict[TaskKey, Dict[str, Any]], b: Dict[TaskKey, Dict[str, Any]]) -> List[str]:
    """Environments whose scores are not comparable: no task in common, or the same seed gave a different task."""
    shared = a.keys() & b.keys()
    changed = {key[0] for key in shared if not _same_task(a[key], b[key])}
    disjoint = ({key[0] for key in a} & {key[0] for key in b}) - {key[0] for key in shared}
    return sorted(changed | disjoint)


def _averages(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Plain mean over the seeds of one recipe. Skipped if a seed has several files or the checkpoints differ in step."""
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for m in models:
        if m["seed"] is not None:
            groups.setdefault((m["family"], m["recipe"], m["variant"], m["difficulty"], m["k"]), []).append(m)
    out = []
    for members in groups.values():
        seeds, steps = {m["seed"] for m in members}, {m["step"] for m in members if m["step"]}
        if len(members) < 2 or len(seeds) < len(members) or len(steps) > 1:
            continue
        envs = [e for e in members[0]["envs"] if all(e in m["envs"] for m in members)]

        def mean(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {k: sum(r[k] for r in rows) / len(rows) for k in ("success", *BEHAVIOUR) if k in rows[0]}

        out.append({"members": [m["id"] for m in members], "label": f"Average of {len(members)} seeds",
                    "different_tasks": sorted({e for m in members for e in m["different_tasks"]}),
                    "envs": {e: mean([m["envs"][e] for m in members]) for e in envs},
                    "overall": mean([m["overall"] for m in members])})
    return out


def overview() -> Dict[str, Any]:
    """All models with their scores, planned ones that are still missing, seed averages and unreadable files."""
    ready, problems = [], []
    for path in files().values():
        try:
            ready.append(_index(*_cache_key(path)))
        except (OSError, ValueError) as e:  # for example a copy that is still in progress
            problems.append({"file": path.name, "error": str(e)})
    ready.sort(key=lambda r: _order(r["model"]))
    models = []
    for r in ready:
        m = r["model"]
        ref = next(x for x in ready if (x["model"]["difficulty"], x["model"]["k"]) == (m["difficulty"], m["k"]))
        models.append({**m, "reference": ref["model"]["id"], "different_tasks": _different_envs(ref["tasks"], r["tasks"])})
    averages = _averages(models)
    present = {m["name"] for m in models}
    models += [{"id": n, "status": "missing", **describe_name(n)} for n in PLANNED if n not in present]
    models.sort(key=_order)
    return {"models": models, "averages": averages, "problems": problems}


# ---- the same task, two models ------------------------------------------------------------------------------------
def pairs(a_id: str, b_id: str) -> Dict[str, Any]:
    """Tasks that both models attempted, matched by env, difficulty, seed and split and checked to be the same task."""
    (a, _), (b, _) = _load(a_id), _load(b_id)
    for r in (a, b):
        if r["model"]["k"] != 1:
            raise ValueError(f"{r['model']['id']} has {r['model']['k']} attempts per task; pairing needs one")
    shared = [key for key in a["tasks"] if key in b["tasks"]]
    same = [key for key in shared if _same_task(a["tasks"][key], b["tasks"][key])]

    def side(t: Dict[str, Any]) -> Dict[str, Any]:
        return {k: t[k] for k in ("success", "reward", "turns")}

    return {"a": a_id, "b": b_id,
            "tasks": [{"env": key[0], "difficulty": key[1], "seed": key[2], "question": a["tasks"][key]["question"],
                       "a": side(a["tasks"][key]), "b": side(b["tasks"][key])} for key in same],
            "unmatched": {"only_a": len(a["tasks"]) - len(shared), "only_b": len(b["tasks"]) - len(shared),
                          "different_task": len(shared) - len(same)}}


def _steps(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Model turns, read with the parser the environment used: a tool call shown here is one that really ran."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        act, text = parse_action(m["content"]), m["content"]
        reply = messages[i + 1]["content"].removeprefix("Observation:\n") if i + 1 < len(messages) else None
        tag = re.search(r"<(tool|answer)>", text) if act.kind != "invalid" else None
        out.append({"kind": act.kind, "thought": re.sub(r"</?think>", "", text[:tag.start()] if tag else "").strip(), "tool": act.name,
                    "arguments": act.arguments, "answer": act.content, "raw": text, "observation": reply,
                    "error": bool(reply and reply.startswith(("Error:", "Format error:")))})
    return out


def pair(a_id: str, b_id: str, env: str, difficulty: int, seed: int) -> Dict[str, Any]:
    """Both full attempts at one task."""
    (a, a_key), (b, b_key) = _load(a_id), _load(b_id)
    key = next((k for k in a["tasks"] if k[:3] == (env, difficulty, seed) and k in b["tasks"]), None)
    if key is None or not _same_task(a["tasks"][key], b["tasks"][key]):
        raise NotFound(f"{env} task {seed} (difficulty {difficulty}) was not attempted by both models")

    def attempt(index: Dict[str, Any], file_key: Tuple[str, int, int]) -> Dict[str, Any]:
        t = _parse(*file_key)["trajectories"][index["tasks"][key]["pos"]]
        info = t.get("info", {})
        grading = ("pass_frac", "excess_sharpe", "format_penalty", "invalid_turns", "exec_error", "error")
        return {"success": bool(t["success"]), "reward": _num(t["reward"]), "turns": t["num_turns"],
                "ending": _ending(t), "tokens": t.get("num_policy_tokens"), "hack_flags": t.get("hack_flags", []),
                "grading": {k: info[k] for k in grading if info.get(k) is not None}, "steps": _steps(t["messages"])}

    ta, tb = a["tasks"][key], b["tasks"][key]
    facts = {**tb["facts"], **ta["facts"]}
    return _plain({"env": env, "difficulty": difficulty, "seed": seed, "split": key[3], "question": ta["question"],
                   "expected": facts.get("gold"), "oracle_sharpe": facts.get("oracle_sharpe"),
                   "a": attempt(a, a_key), "b": attempt(b, b_key)})
