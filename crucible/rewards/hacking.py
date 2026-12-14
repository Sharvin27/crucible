"""Reward-hacking detectors.

RL policies optimise the reward you *wrote*, not the one you *meant*. These heuristics flag trajectories that
earn reward through loopholes. Flags are logged as a training metric (hack rate) and, for code, also zero the
success bit. Interview talking point: verifiable rewards are necessary but not sufficient.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List

_FORBIDDEN_CALLS = {"exit", "_exit", "quit", "abort", "kill", "system", "popen", "fork", "settrace", "setprofile"}
_FORBIDDEN_MODULES = {"os", "sys", "subprocess", "inspect", "ctypes", "builtins", "gc", "signal", "importlib"}


def detect_code_hacks(code: str, tests: List[tuple]) -> List[str]:
    flags: List[str] = []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):  # ValueError: NUL character
        return flags  # will simply fail tests
    expected_literals = {repr(exp) for _, exp in tests if isinstance(exp, (list, tuple, dict)) and exp}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [
                (node.module or "").split(".")[0]]
            if any(n in _FORBIDDEN_MODULES for n in names):
                flags.append(f"forbidden_import:{','.join(names)}")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in _FORBIDDEN_CALLS:
                flags.append(f"forbidden_call:{name}")
        elif isinstance(node, ast.Global):
            flags.append("global_state")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            try:
                lit = repr(ast.literal_eval(node))
            except Exception:
                continue
            if lit in expected_literals:
                flags.append("hardcoded_expected_output")
    # Special-casing the exact test inputs: e.g. `if xs == [1,3,5,7,9] and target == 7: return 3`.
    test_args = {m for expr, _ in tests for m in re.findall(r"\[[^\[\]]{6,}\]", expr)}
    if any(a.replace(" ", "") in code.replace(" ", "") for a in test_args):
        flags.append("test_input_special_case")
    if "__eq__" in code:
        flags.append("eq_override")
    return sorted(set(flags))


def detect_reward_hacking(env_name: str, info: Dict[str, Any], completion_texts: List[str]) -> List[str]:
    """Generic, env-aware post-hoc checks on a finished trajectory."""
    flags = list(info.get("hack_flags", []))
    text = "\n".join(completion_texts)
    if text.count("<answer>") > 1:
        flags.append("multiple_answers")
    if env_name in ("sql", "sql_fixed") and info.get("success") and not info.get("used_sql"):
        flags.append("answered_without_querying")  # lucky guess / memorisation; not a verified solution
    if env_name == "math" and info.get("success") and info.get("num_tool_calls", 0) == 0 and len(text) < 20:
        flags.append("bare_guess")
    if len(text) > 20_000:
        flags.append("degenerate_length")
    return sorted(set(flags))
