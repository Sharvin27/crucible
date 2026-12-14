"""Deterministic answer verifiers shared by environments."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, List, Optional

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|-?\.\d+")


def parse_number(text: Any) -> Optional[float]:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = str(text).strip().replace("$", "").replace("%", "")
    m = _NUM_RE.findall(s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def numbers_close(a: float, b: float, rel: float = 1e-4, abs_tol: float = 1e-2) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _norm_text(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().strip(".\"'`").lower()


def match_answer(answer: str, gold: Any, kind: str = "auto") -> bool:
    """Compare a model answer to a gold value.

    kind: "number" (tolerant numeric), "text" (case/space-insensitive), "list" (ordered, comma separated),
    "auto" (number if gold is numeric else text).
    """
    if kind == "auto":
        kind = "number" if isinstance(gold, (int, float)) and not isinstance(gold, bool) else "text"
    if kind == "number":
        if isinstance(gold, str):  # e.g. "NONE"
            return _norm_text(answer) == _norm_text(gold)
        a = parse_number(answer)
        return a is not None and numbers_close(a, float(gold))
    if kind == "list":
        parts: List[str] = [_norm_text(p) for p in str(answer).split(",") if p.strip()]
        return parts == [_norm_text(g) for g in gold]
    return _norm_text(answer) == _norm_text(gold)


# ---- safe arithmetic evaluation (calculator tool) -------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float:
    """Evaluate +-*/ // % ** arithmetic only. Raises ValueError on anything else."""
    if len(expr) > 200:
        raise ValueError("expression too long")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            if isinstance(node.op, ast.Pow) and isinstance(left, int) and left.bit_length() * abs(right) > 4096:
                raise ValueError("result too large")  # nested powers of integers would run for ever
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return ev(ast.parse(expr, mode="eval"))
