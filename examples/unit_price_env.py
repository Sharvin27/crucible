"""A small environment of your own, ready for the audit:

    crucible audit examples/unit_price_env.py --difficulties 1 2

It fails on purpose. Every training pack holds one item, so a policy that answers with the pack price is always right in
training and wrong on every test task. Change ``PACKS["train"]`` to (2, 12) and the audit passes that check.
"""

import random

from crucible.envs.base import ToolEnv
from crucible.rewards.verifiers import match_answer

PACKS = {"train": (1, 1), "test": (2, 12)}  # smallest and largest pack


class UnitPriceEnv(ToolEnv):
    name = "unit_price"
    max_turns = 3
    instructions = "Answer with the number only."

    def _generate_task(self, seed, difficulty):
        rng = random.Random(seed)
        self.pack = rng.randint(*PACKS[self.split])
        self.gold = rng.randint(1, 20) * difficulty  # price of one item
        self.total = self.pack * self.gold
        things = rng.choice(["pens", "apples", "bolts", "mugs", "cards", "bulbs", "socks"])
        return f"A pack with {self.pack} {things} costs ${self.total}. What is the price per item?"

    def tools(self):
        return []

    def call_tool(self, name, args):
        raise ValueError(name)

    def grade(self, answer):
        ok = match_answer(answer, self.gold, "number")
        return float(ok), {"success": ok}

    # Optional: what the audit cannot know by itself
    def habits(self):
        """Wrong method -> the answer it gives on this task."""
        return {"answers with the price of the pack": str(self.total)}
