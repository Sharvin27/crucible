"""Multi-step arithmetic word problems with a calculator tool (GSM8K-flavoured, procedurally generated).

Difficulty 1-3 = number of reasoning steps. 4-5 = problems that need several ideas (``math_hard``). Optional: ``MathEnv(dataset="gsm8k")`` loads real GSM8K from the HF hub
(needs ``datasets``), which is what we use for the headline eval on the A100.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from crucible.envs.base import ToolEnv, ToolSpec, register
from crucible.envs.math_hard import hard_problem
from crucible.rewards.verifiers import match_answer, parse_number, safe_eval

NAMES = ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farah", "Gus", "Hana", "Ines", "Jun"]
ITEMS = [("apples", 3), ("notebooks", 4), ("stickers", 1), ("marbles", 2), ("cookies", 2), ("pencils", 1)]


def _gen_problem(rng: random.Random, steps: int) -> Tuple[str, float]:
    name = rng.choice(NAMES)
    item, price = rng.choice(ITEMS)
    qty = rng.randint(5, 40)
    text = [f"{name} has {qty} {item}."]
    val = qty
    ops = [
        ("buys {n} more", lambda v, n: v + n),
        ("gives away {n}", lambda v, n: v - n),
        ("doubles the collection", lambda v, n: v * 2),
        ("receives {n} packs of 6", lambda v, n: v + 6 * n),
        ("splits them equally into {n} boxes and keeps one box", lambda v, n: v // n),
    ]
    for _ in range(max(1, steps)):
        tmpl, fn = rng.choice(ops)
        n = rng.randint(2, 9)
        if "splits" in tmpl and val < n:
            tmpl, fn = ops[0]
        if "gives away" in tmpl and val - n < 0:
            tmpl, fn = ops[0]
        text.append(f"Then {name} " + tmpl.format(n=n) + ".")
        val = fn(val, n)
    if rng.random() < 0.5:
        text.append(f"Each of the {item} is worth ${price}. What is the total value in dollars?")
        val = val * price
    else:
        text.append(f"How many {item} does {name} have now?")
    return " ".join(text), float(val)


@register("math")
class MathEnv(ToolEnv):
    max_turns = 6
    instructions = ("Solve the math word problem. You may use the calculator tool for arithmetic. "
                    "Give only the final number in the answer tag.")

    def __init__(self, max_turns: Optional[int] = None, dataset: Optional[str] = None):
        super().__init__(max_turns)
        self.dataset = dataset
        self._ds = None
        self.mistakes: Dict[str, float] = {}  # difficulty 4-5: wrong method -> the number it gives
        self.question_type = ""

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = random.Random(seed)
        if self.dataset == "gsm8k":
            if self._ds is None:
                from datasets import load_dataset  # lazy, optional

                self._ds = {s: load_dataset("openai/gsm8k", "main", split=s) for s in ("train", "test")}
            ds = self._ds[self.split]
            row = ds[seed % len(ds)]
            self.gold = parse_number(row["answer"].split("####")[-1])
            return row["question"]
        self.mistakes, self.question_type = {}, ""
        if difficulty > 3:
            question, self.gold, self.mistakes, self.question_type = hard_problem(rng, min(difficulty, 5), self.split)
            return question
        question, self.gold = _gen_problem(rng, steps=difficulty + 1)
        return question

    def tools(self) -> List[ToolSpec]:
        return [ToolSpec("calculator", "Evaluate an arithmetic expression (+ - * / // % **).",
                         {"expression": {"type": "string"}})]

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        v = safe_eval(str(args.get("expression", "")))
        return str(int(v)) if float(v).is_integer() else f"{v:.6g}"

    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]:
        ok = match_answer(answer, self.gold, "number")
        info = {"success": ok, "gold": self.gold}
        if self.question_type:
            info["question_type"] = self.question_type
        return (1.0 if ok else 0.0), info
