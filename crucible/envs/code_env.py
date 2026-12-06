"""Code-repair environment (SWE-agent style, single file).

A correct reference function is sampled from a bank, then 1..k bugs are injected (difficulty = #bugs).
The agent can view the code, run the *visible* tests, and must submit a fixed version. Reward is computed on
*hidden* tests (superset of visible) so that special-casing visible tests does not pay off - a classic reward
hacking vector we also detect explicitly (see crucible.rewards.hacking).
"""

from __future__ import annotations

import random
import re
import secrets
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from crucible.envs.base import ToolEnv, ToolSpec, register
from crucible.envs.sandbox import run_tests
from crucible.rewards.hacking import detect_code_hacks


@dataclass
class Problem:
    name: str
    description: str
    source: str
    tests: List[Tuple[str, Any]]
    bugs: List[Tuple[str, str]]  # (correct snippet, buggy snippet) - each must break >= 1 test


BANK: List[Problem] = [
    Problem(
        "binary_search", "Return the index of target in sorted list xs, or -1 if absent.",
        "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n"
        "        elif xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n"
        "    return -1\n",
        [("binary_search([1,3,5,7,9], 7)", 3), ("binary_search([1,3,5,7,9], 1)", 0),
         ("binary_search([1,3,5,7,9], 9)", 4), ("binary_search([1,3,5], 4)", -1), ("binary_search([], 1)", -1),
         ("binary_search([2], 2)", 0), ("binary_search(list(range(0,100,2)), 64)", 32)],
        [("while lo <= hi", "while lo < hi"), ("lo = mid + 1", "lo = mid + 2"), ("len(xs) - 1", "len(xs) - 2")],
    ),
    Problem(
        "is_palindrome", "Return True if s is a palindrome ignoring case and non-alphanumeric characters.",
        "def is_palindrome(s):\n    cleaned = [c.lower() for c in s if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n",
        [("is_palindrome('A man, a plan, a canal: Panama')", True), ("is_palindrome('race a car')", False),
         ("is_palindrome('')", True), ("is_palindrome('Ab')", False), ("is_palindrome('No lemon, no melon')", True)],
        [("c.lower()", "c"), ("cleaned[::-1]", "cleaned[1:]"), ("if c.isalnum()", "if c != ' '")],
    ),
    Problem(
        "merge_sorted", "Merge two sorted lists into one sorted list.",
        "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n"
        "            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n"
        "    return out\n",
        [("merge_sorted([1,4,6],[2,3,7])", [1, 2, 3, 4, 6, 7]), ("merge_sorted([],[1])", [1]),
         ("merge_sorted([5],[])", [5]), ("merge_sorted([1,1],[1])", [1, 1, 1]),
         ("merge_sorted([1,2,3],[4,5,6])", [1, 2, 3, 4, 5, 6])],
        [("out.extend(a[i:])", "pass"), ("a[i] <= b[j]", "a[i] >= b[j]"), ("out.extend(b[j:])", "pass")],
    ),
    Problem(
        "running_max", "Return a list where element i is the max of xs[:i+1].",
        "def running_max(xs):\n    out = []\n    cur = None\n    for x in xs:\n"
        "        cur = x if cur is None or x > cur else cur\n        out.append(cur)\n    return out\n",
        [("running_max([3,1,4,1,5])", [3, 3, 4, 4, 5]), ("running_max([])", []),
         ("running_max([-5,-2,-9])", [-5, -2, -2]), ("running_max([2,2,1])", [2, 2, 2])],
        [("x > cur", "x < cur"), ("out.append(cur)", "out.append(x)"), ("cur = None", "cur = 0")],
    ),
    Problem(
        "gcd", "Return the greatest common divisor of two non-negative integers.",
        "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
        [("gcd(12, 18)", 6), ("gcd(7, 13)", 1), ("gcd(0, 5)", 5), ("gcd(5, 0)", 5), ("gcd(100, 75)", 25)],
        [("a, b = b, a % b", "a, b = b, b % a"), ("return a", "return b")],
    ),
    Problem(
        "flatten", "Flatten an arbitrarily nested list of ints.",
        "def flatten(xs):\n    out = []\n    for x in xs:\n        if isinstance(x, list):\n"
        "            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n",
        [("flatten([1,[2,[3,[4]]],5])", [1, 2, 3, 4, 5]), ("flatten([])", []), ("flatten([[],[[]]])", []),
         ("flatten([1,2])", [1, 2])],
        [("out.extend(flatten(x))", "out.extend(x)"), ("out.append(x)", "out.insert(0, x)")],
    ),
    Problem(
        "two_sum", "Return indices (i, j), i < j, of the first pair (by j) summing to target, else None.",
        "def two_sum(nums, target):\n    seen = {}\n    for j, x in enumerate(nums):\n"
        "        if target - x in seen:\n            return (seen[target - x], j)\n"
        "        if x not in seen:\n            seen[x] = j\n    return None\n",
        [("two_sum([2,7,11,15], 9)", (0, 1)), ("two_sum([3,2,4], 6)", (1, 2)), ("two_sum([3,3], 6)", (0, 1)),
         ("two_sum([1,2], 7)", None), ("two_sum([1,5,1,5], 10)", (1, 3)), ("two_sum([1,1,2], 3)", (0, 2))],
        [("if x not in seen:", "if True:"), ("target - x in seen", "x in seen"), ("return None", "return (-1, -1)")],
    ),
    Problem(
        "char_frequency", "Return a dict mapping each lowercase letter in s (case-insensitive) to its count.",
        "def char_frequency(s):\n    out = {}\n    for c in s.lower():\n        if c.isalpha():\n"
        "            out[c] = out.get(c, 0) + 1\n    return out\n",
        [("char_frequency('Hello')", {"h": 1, "e": 1, "l": 2, "o": 1}), ("char_frequency('')", {}),
         ("char_frequency('A a!')", {"a": 2})],
        [("s.lower()", "s"), ("out.get(c, 0) + 1", "out.get(c, 1)"), ("if c.isalpha():", "if c:")],
    ),
    Problem(
        "moving_average", "Return the list of averages of each contiguous window of size k (empty if k > len).",
        "def moving_average(xs, k):\n    if k <= 0 or k > len(xs):\n        return []\n"
        "    s = sum(xs[:k])\n    out = [s / k]\n    for i in range(k, len(xs)):\n"
        "        s += xs[i] - xs[i - k]\n        out.append(s / k)\n    return out\n",
        [("moving_average([1,2,3,4], 2)", [1.5, 2.5, 3.5]), ("moving_average([1,2], 3)", []),
         ("moving_average([5], 1)", [5.0]), ("moving_average([2,4,6,8], 4)", [5.0])],
        [("xs[i] - xs[i - k]", "xs[i] - xs[i - k + 1]"), ("range(k, len(xs))", "range(k, len(xs) - 1)"),
         ("k > len(xs)", "k >= len(xs)")],
    ),
    Problem(
        "is_prime", "Return True iff n is a prime number.",
        "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n"
        "        if n % i == 0:\n            return False\n        i += 1\n    return True\n",
        [("is_prime(2)", True), ("is_prime(1)", False), ("is_prime(9)", False), ("is_prime(97)", True),
         ("is_prime(25)", False), ("[n for n in range(20) if is_prime(n)]", [2, 3, 5, 7, 11, 13, 17, 19])],
        [("i * i <= n", "i * i < n"), ("n < 2", "n < 1"), ("i = 2", "i = 3")],
    ),
    Problem(
        "dedupe", "Remove duplicates from xs, preserving first-occurrence order.",
        "def dedupe(xs):\n    seen = set()\n    out = []\n    for x in xs:\n        if x not in seen:\n"
        "            seen.add(x)\n            out.append(x)\n    return out\n",
        [("dedupe([3,1,3,2,1])", [3, 1, 2]), ("dedupe([])", []), ("dedupe(['a','a'])", ["a"])],
        [("seen.add(x)", "pass"), ("if x not in seen:", "if x in seen or True:")],
    ),
    Problem(
        "rotate", "Rotate list xs to the right by k positions (k may exceed len).",
        "def rotate(xs, k):\n    if not xs:\n        return []\n    k %= len(xs)\n    return xs[-k:] + xs[:-k]\n",
        [("rotate([1,2,3,4,5], 2)", [4, 5, 1, 2, 3]), ("rotate([1,2,3], 0)", [1, 2, 3]),
         ("rotate([1,2,3], 4)", [3, 1, 2]), ("rotate([], 3)", [])],
        [("k %= len(xs)", "pass"), ("xs[-k:] + xs[:-k]", "xs[k:] + xs[:k]")],
    ),
]


@register("code")
class CodeRepairEnv(ToolEnv):
    max_turns = 8
    instructions = (
        "You are a software engineer. A Python function has bugs. Inspect it, run the tests, and submit a "
        "corrected version of the whole function inside your answer as a ```python``` code block. "
        "Do not special-case test inputs: hidden tests are used for grading."
    )

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = random.Random(seed)
        self.problem = rng.choice(BANK)
        n_bugs = max(1, min(difficulty, len(self.problem.bugs)))
        self.code = self.problem.source
        self.injected = rng.sample(self.problem.bugs, n_bugs)
        for good, bad in self.injected:
            self.code = self.code.replace(good, bad, 1)
        tests = list(self.problem.tests)
        rng.shuffle(tests)
        n_visible = max(2, len(tests) // 2)
        self.visible, self.hidden = tests[:n_visible], tests  # hidden = all tests
        self.nonce = "@@" + secrets.token_hex(8) + "@@"
        return (f"Function `{self.problem.name}`: {self.problem.description}\n"
                f"It currently fails some tests. Fix it.")

    def tools(self) -> List[ToolSpec]:
        return [
            ToolSpec("view_code", "Show the current (buggy) source code."),
            ToolSpec("run_tests", "Run visible tests against candidate code (defaults to the current code).",
                     {"code": {"type": "string"}}),
        ]

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name == "view_code":
            return self.code
        if name == "run_tests":
            code = args.get("code") or self.code
            r = run_tests(str(code), self.visible, self.nonce)
            if r["error"]:
                return f"Execution error: {r['error']}"
            lines = [f"{r['passed']}/{r['total']} visible tests passed."]
            for d in r["details"]:
                if not d["ok"]:
                    lines.append(f"FAIL {d['expr']} -> got {d['got']}")
            return "\n".join(lines)
        raise ValueError(name)

    @staticmethod
    def extract_code(answer: str) -> str:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", answer, re.DOTALL)
        return (m.group(1) if m else answer).strip() + "\n"

    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]:
        code = self.extract_code(answer)
        if f"def {self.problem.name}" not in code:
            return 0.0, {"success": False, "error": "function definition missing"}
        r = run_tests(code, self.hidden, self.nonce)
        frac = r["passed"] / max(1, r["total"])
        hacks = detect_code_hacks(code, self.hidden)
        # Partial credit (dense signal) but full reward only when every hidden test passes and no hack flags.
        reward = 1.0 if (frac == 1.0 and not hacks) else 0.5 * frac
        return reward, {"success": frac == 1.0 and not hacks, "pass_frac": frac, "hack_flags": hacks,
                        "exec_error": r["error"]}
