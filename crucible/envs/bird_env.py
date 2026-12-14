"""Outside benchmark: BIRD dev (https://bird-bench.github.io, CC BY-SA 4.0), real questions over real SQLite databases.

Evaluation only, nothing here is used for training. The agents of this repo answer with one value, so this uses the questions
whose reference query returns exactly one value. Scores are therefore *not* comparable with the BIRD leaderboard, which
grades the SQL text of all questions. They do compare our own models on questions nobody here wrote.

    CRUCIBLE_BIRD_DIR=/data/bird crucible eval --envs bird --n 200 ...      # folder with dev.json and dev_databases/
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from crucible.envs.base import register
from crucible.envs.sql_env import SQLEnv
from crucible.rewards.verifiers import parse_number

INDEX = "single_value.json"


def _connect(root: Path, db: str) -> sqlite3.Connection:
    path = root / "dev_databases" / db / f"{db}.sqlite"
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def build_index(root: Path, step_limit: int = 20_000) -> List[Dict[str, Any]]:
    """Run every reference query once and keep the questions with a single, non-empty value."""
    items = []
    for i, q in enumerate(json.loads((root / "dev.json").read_text(encoding="utf-8"))):
        conn = _connect(root, q["db_id"])
        try:
            steps = iter(range(step_limit))
            conn.set_progress_handler(lambda steps=steps: next(steps, None) is None, 100_000)
            rows = conn.execute(q["SQL"]).fetchmany(2)
        except sqlite3.Error:
            rows = []
        finally:
            conn.close()
        if len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], (int, float, str)) and str(rows[0][0]).strip():
            items.append({"id": q.get("question_id", i), "db": q["db_id"], "question": q["question"], "gold": rows[0][0],
                          "evidence": q.get("evidence", ""), "level": q.get("difficulty", ""), "sql": q["SQL"]})
    random.Random(0).shuffle(items)  # the file is sorted by database, and evaluations use the first n
    return items


@lru_cache(maxsize=2)
def load_index(root: str) -> List[Dict[str, Any]]:
    cache = Path(root) / INDEX
    if not cache.exists():
        part = cache.with_suffix(f".{os.getpid()}")  # two evaluations may start at the same time
        part.write_text(json.dumps(build_index(Path(root))), encoding="utf-8")
        part.replace(cache)
    return json.loads(cache.read_text(encoding="utf-8"))


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@register("bird")
class BirdEnv(SQLEnv):
    """Single-value questions of BIRD dev. ``seed`` is the question, ``difficulty`` is ignored."""

    def _generate_task(self, seed: int, difficulty: int) -> str:
        if self.split != "test":
            raise ValueError("bird is an outside benchmark: it has no training split")
        root = os.environ["CRUCIBLE_BIRD_DIR"]
        items = load_index(root)
        self.item = items[self.seed % len(items)]
        self.close()
        self.conn = _connect(Path(root), self.item["db"])
        self.gold, self.gold_sql = self.item["gold"], self.item["sql"]
        self.kind = "text" if isinstance(self.gold, str) else "number"
        self.wrong_sql, self.question_type = [], f"{self.item['db']}/{self.item['level']}"
        hint = self.item["evidence"].strip()
        return self.item["question"].strip() + (f"\nHint: {hint}" if hint else "")

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name != "describe_table":
            return re.sub(r"[^|\n]{200,}", lambda m: m[0][:200] + "...", super().call_tool(name, args))
        table = str(args.get("table", "")).strip("\"'`[] ")
        cols = self.conn.execute(f"PRAGMA table_info({quoted(table)})").fetchall()
        if not cols:
            return f"Error: no such table {table!r}"
        # real schemas have names like "Free Meal Count (K-12)", which only work in quotes
        return "\n".join(f"{c[1] if c[1].isidentifier() else quoted(c[1])} {c[2]}" for c in cols)

    def grade(self, answer: str):
        reward, info = super().grade(answer)
        if self.kind == "number":  # stricter than ``sql`` on small numbers, where 0 would pass for 0.008
            value, gold = parse_number(answer), float(self.gold)
            decimals = re.search(r"\.(\d{2,})\D*$", answer.strip())  # 33.33 for 33.3333: the question rarely says how many
            ok = value is not None and (math.isclose(value, gold, rel_tol=1e-4)
                                        or bool(decimals and value and value == round(gold, len(decimals[1]))))
            reward, info = float(ok), {**info, "success": ok}
        return reward, info
