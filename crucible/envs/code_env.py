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

# Added after the first SFT run, which saturated on the 12 functions above.
BANK += [
    Problem(
        "factorial", "Return n! for non-negative integer n.",
        "def factorial(n):\n"
        "    out = 1\n"
        "    for i in range(2, n + 1):\n"
        "        out *= i\n"
        "    return out\n",
        [("factorial(0)", 1),
         ("factorial(5)", 120),
         ("factorial(1)", 1),
         ("factorial(3)", 6),
         ("factorial(2)", 2)],
        [("n + 1", "n"), ("out *= i", "out += i"), ("out = 1", "out = 0")],
    ),
    Problem(
        "fibonacci", "Return the n-th Fibonacci number, with fibonacci(0) = 0 and fibonacci(1) = 1.",
        "def fibonacci(n):\n"
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n",
        [("fibonacci(0)", 0),
         ("fibonacci(1)", 1),
         ("fibonacci(2)", 1),
         ("fibonacci(10)", 55),
         ("fibonacci(6)", 8)],
        [("a, b = 0, 1", "a, b = 1, 2"), ("return a", "return b"), ("range(n)", "range(n + 2)")],
    ),
    Problem(
        "count_vowels", "Count the vowels (a, e, i, o, u) in s, ignoring case.",
        "def count_vowels(s):\n"
        "    total = 0\n"
        "    for c in s.lower():\n"
        "        if c in 'aeiou':\n"
        "            total += 1\n"
        "    return total\n",
        [("count_vowels('Hello')", 2),
         ("count_vowels('AEIOU')", 5),
         ("count_vowels('xyz')", 0),
         ("count_vowels('')", 0),
         ("count_vowels('Umbrella')", 3)],
        [("s.lower()", "s"), ("'aeiou'", "'aeio'"), ("total = 0", "total = 1")],
    ),
    Problem(
        "cumulative_sum", "Return the list of running totals of xs.",
        "def cumulative_sum(xs):\n"
        "    out = []\n"
        "    total = 0\n"
        "    for x in xs:\n"
        "        total += x\n"
        "        out.append(total)\n"
        "    return out\n",
        [("cumulative_sum([1,2,3])", [1, 3, 6]),
         ("cumulative_sum([])", []),
         ("cumulative_sum([5])", [5]),
         ("cumulative_sum([2,-2,4])", [2, 0, 4])],
        [("total += x", "total = x"), ("out.append(total)", "out.append(x + 1)"), ("total = 0", "total = 1")],
    ),
    Problem(
        "remove_at", "Return a copy of list xs without the item at index i; return xs unchanged if i is out of range.",
        "def remove_at(xs, i):\n"
        "    if i < 0 or i >= len(xs):\n"
        "        return xs\n"
        "    return xs[:i] + xs[i + 1:]\n",
        [("remove_at([1,2,3], 1)", [1, 3]),
         ("remove_at([1,2,3], 3)", [1, 2, 3]),
         ("remove_at([1,2,3], 2)", [1, 2]),
         ("remove_at([4,5], 0)", [5]),
         ("remove_at([1,2], -1)", [1, 2])],
        [("xs[i + 1:]", "xs[i:]"), ("i >= len(xs)", "i >= len(xs) - 1"), ("i < 0 or", "i < -5 or")],
    ),
    Problem(
        "count_words", "Return a dict mapping each whitespace-separated word in text (lowercased) to its count.",
        "def count_words(text):\n"
        "    counts = {}\n"
        "    for w in text.lower().split():\n"
        "        counts[w] = counts.get(w, 0) + 1\n"
        "    return counts\n",
        [("count_words('the cat The')", {'the': 2, 'cat': 1}),
         ("count_words('')", {}),
         ("count_words('a  a b')", {'a': 2, 'b': 1}),
         ("count_words('One')", {'one': 1})],
        [("text.lower().split()", "text.split()"), (".split()", ".split(' ')"), ("counts.get(w, 0) + 1", "counts.get(w, 0) + 2")],
    ),
    Problem(
        "is_sorted", "Return True if list xs is in non-decreasing order.",
        "def is_sorted(xs):\n"
        "    for i in range(len(xs) - 1):\n"
        "        if xs[i] > xs[i + 1]:\n"
        "            return False\n"
        "    return True\n",
        [("is_sorted([1,2,2,3])", True),
         ("is_sorted([3,1])", False),
         ("is_sorted([])", True),
         ("is_sorted([1,2,0])", False),
         ("is_sorted([7])", True),
         ("is_sorted([2,1,3])", False)],
        [("xs[i] > xs[i + 1]", "xs[i] >= xs[i + 1]"), ("len(xs) - 1", "len(xs) - 2"), ("return False", "return True")],
    ),
    Problem(
        "zip_longest_fill", "Pair up items of a and b by position as tuples, using fill where the shorter list has no item.",
        "def zip_longest_fill(a, b, fill):\n"
        "    out = []\n"
        "    for i in range(max(len(a), len(b))):\n"
        "        x = a[i] if i < len(a) else fill\n"
        "        y = b[i] if i < len(b) else fill\n"
        "        out.append((x, y))\n"
        "    return out\n",
        [("zip_longest_fill([1,2],[3], 0)", [(1, 3), (2, 0)]),
         ("zip_longest_fill([],[1,2], 9)", [(9, 1), (9, 2)]),
         ("zip_longest_fill([],[], 0)", []),
         ("zip_longest_fill([1],[2], 0)", [(1, 2)])],
        [("max(len(a), len(b))", "min(len(a), len(b))"), ("(x, y)", "(y, x)"), ("b[i] if i < len(b) else fill", "b[i] if i < len(b) else x")],
    ),
    Problem(
        "clamp_all", "Limit every number in xs to the range [lo, hi].",
        "def clamp_all(xs, lo, hi):\n"
        "    out = []\n"
        "    for x in xs:\n"
        "        if x < lo:\n"
        "            x = lo\n"
        "        elif x > hi:\n"
        "            x = hi\n"
        "        out.append(x)\n"
        "    return out\n",
        [("clamp_all([1,5,10], 2, 8)", [2, 5, 8]),
         ("clamp_all([], 0, 1)", []),
         ("clamp_all([3], 3, 3)", [3]),
         ("clamp_all([-4,4], -1, 1)", [-1, 1])],
        [("x = lo", "x = hi"), ("x > hi", "x > lo"), ("out.append(x)", "out.insert(0, x)")],
    ),
    Problem(
        "common_prefix", "Return the longest common prefix of the strings in words ('' if the list is empty).",
        "def common_prefix(words):\n"
        "    if not words:\n"
        "        return ''\n"
        "    prefix = words[0]\n"
        "    for w in words[1:]:\n"
        "        while not w.startswith(prefix):\n"
        "            prefix = prefix[:-1]\n"
        "    return prefix\n",
        [("common_prefix(['flower','flow','flight'])", 'fl'),
         ("common_prefix([])", ''),
         ("common_prefix(['dog','car'])", ''),
         ("common_prefix(['same','same'])", 'same'),
         ("common_prefix(['ab','abc','a'])", 'a')],
        [("words[1:]", "words[2:]"), ("prefix[:-1]", "prefix[:-2]"), ("return prefix", "return prefix[1:]")],
    ),
    Problem(
        "matrix_diagonal_sum", "Return the sum of the main diagonal of a square matrix.",
        "def matrix_diagonal_sum(m):\n"
        "    total = 0\n"
        "    for i in range(len(m)):\n"
        "        total += m[i][i]\n"
        "    return total\n",
        [("matrix_diagonal_sum([[1,2],[3,4]])", 5),
         ("matrix_diagonal_sum([[7]])", 7),
         ("matrix_diagonal_sum([])", 0),
         ("matrix_diagonal_sum([[1,0,2],[0,5,0],[3,0,9]])", 15)],
        [("m[i][i]", "m[i][0]"), ("range(len(m))", "range(1, len(m))"), ("total = 0", "total = 1")],
    ),
    Problem(
        "interleave", "Alternate items of two equal-length lists, starting with a.",
        "def interleave(a, b):\n"
        "    out = []\n"
        "    for x, y in zip(a, b):\n"
        "        out.append(x)\n"
        "        out.append(y)\n"
        "    return out\n",
        [("interleave([1,2],[3,4])", [1, 3, 2, 4]),
         ("interleave([],[])", []),
         ("interleave(['a'],['b'])", ['a', 'b']),
         ("interleave([1,1],[0,0])", [1, 0, 1, 0])],
        [("zip(a, b)", "zip(b, a)"), ("out.append(y)", "pass"), ("zip(a", "zip(a[1:]")],
    ),
    Problem(
        "count_inversions", "Count pairs i < j with xs[i] > xs[j].",
        "def count_inversions(xs):\n"
        "    total = 0\n"
        "    for i in range(len(xs)):\n"
        "        for j in range(i + 1, len(xs)):\n"
        "            if xs[i] > xs[j]:\n"
        "                total += 1\n"
        "    return total\n",
        [("count_inversions([3,1,2])", 2),
         ("count_inversions([1,2,3])", 0),
         ("count_inversions([])", 0),
         ("count_inversions([2,2])", 0),
         ("count_inversions([4,3,2,1])", 6)],
        [("xs[i] > xs[j]", "xs[i] >= xs[j]"), ("total += 1", "total += 2"), ("total = 0", "total = 3")],
    ),
    Problem(
        "parse_key_values", "Parse 'a=1;b=2' into a dict of strings; skip parts without '='. Values may contain '='.",
        "def parse_key_values(s):\n"
        "    out = {}\n"
        "    for part in s.split(';'):\n"
        "        if '=' in part:\n"
        "            key, value = part.split('=', 1)\n"
        "            out[key.strip()] = value.strip()\n"
        "    return out\n",
        [("parse_key_values('a=1;b=2')", {'a': '1', 'b': '2'}),
         ("parse_key_values('')", {}),
         ("parse_key_values(' x = y ;z')", {'x': 'y'}),
         ("parse_key_values('k=a=b')", {'k': 'a=b'})],
        [("key.strip()", "key"), ("part.split('=', 1)", "part.rsplit('=', 1)"), ("s.split(';')", "s.split(',')")],
    ),
    Problem(
        "majority", "Return the item that appears in more than half of xs, or None.",
        "def majority(xs):\n"
        "    counts = {}\n"
        "    for x in xs:\n"
        "        counts[x] = counts.get(x, 0) + 1\n"
        "    for x, c in counts.items():\n"
        "        if c > len(xs) / 2:\n"
        "            return x\n"
        "    return None\n",
        [("majority([1,1,2])", 1),
         ("majority([1,2])", None),
         ("majority([])", None),
         ("majority([3])", 3),
         ("majority([1,2,2,1])", None),
         ("majority(['a','b','b','b'])", 'b')],
        [("c > len(xs) / 2", "c >= len(xs) / 2"), ("counts.get(x, 0) + 1", "1"), ("return x", "return c")],
    ),
    Problem(
        "spiral_first_ring", "Return the outer ring of a rectangular matrix clockwise, starting at the top left.",
        "def spiral_first_ring(m):\n"
        "    if not m:\n"
        "        return []\n"
        "    if len(m) == 1:\n"
        "        return m[0][:]\n"
        "    if len(m[0]) == 1:\n"
        "        return [row[0] for row in m]\n"
        "    top = m[0][:]\n"
        "    right = [row[-1] for row in m[1:-1]]\n"
        "    bottom = m[-1][::-1]\n"
        "    left = [row[0] for row in m[1:-1]][::-1]\n"
        "    return top + right + bottom + left\n",
        [("spiral_first_ring([[1,2,3],[4,5,6],[7,8,9]])", [1, 2, 3, 6, 9, 8, 7, 4]),
         ("spiral_first_ring([])", []),
         ("spiral_first_ring([[1,2]])", [1, 2]),
         ("spiral_first_ring([[1],[2],[3]])", [1, 2, 3]),
         ("spiral_first_ring([[1,2],[3,4],[5,6],[7,8]])", [1, 2, 4, 6, 8, 7, 5, 3])],
        [("m[-1][::-1]", "m[-1][:]"), ("[row[-1] for row in m[1:-1]]", "[row[-1] for row in m[1:]]"), ("for row in m[1:-1]][::-1]", "for row in m[1:-1]]")],
    ),
]

# Functions used only by the test split. A new seed is not a new task here: training sees every BANK function and bug, so
# a test split drawn from BANK would measure recall, not repair skill.
TEST_BANK: List[Problem] = [
    Problem(
        "run_length_encode", "Return a list of (item, count) pairs for consecutive equal items of xs.",
        "def run_length_encode(xs):\n    out = []\n    for x in xs:\n        if out and out[-1][0] == x:\n"
        "            out[-1] = (x, out[-1][1] + 1)\n        else:\n            out.append((x, 1))\n    return out\n",
        [("run_length_encode([1,1,2,1])", [(1, 2), (2, 1), (1, 1)]), ("run_length_encode([])", []),
         ("run_length_encode('aaab')", [("a", 3), ("b", 1)]), ("run_length_encode([5])", [(5, 1)]),
         ("run_length_encode([0,0,0,0])", [(0, 4)])],
        [("out[-1][0] == x", "out[0][0] == x"), ("out[-1][1] + 1", "out[-1][1]"),
         ("out.append((x, 1))", "out.append((x, 0))")],
    ),
    Problem(
        "balanced", "Return True if every bracket in s ((), [], {}) is closed in the right order; ignore other characters.",
        "def balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for c in s:\n"
        "        if c in '([{':\n            stack.append(c)\n        elif c in pairs:\n"
        "            if not stack or stack.pop() != pairs[c]:\n                return False\n"
        "    return not stack\n",
        [("balanced('([]{})')", True), ("balanced('([)]')", False), ("balanced('((')", False), ("balanced(')')", False),
         ("balanced('a(b)c')", True), ("balanced('')", True), ("balanced('{[}')", False)],
        [("return not stack", "return True"), ("stack.pop() != pairs[c]", "stack.pop() == pairs[c]"),
         ("if not stack or", "if stack and")],
    ),
    Problem(
        "transpose", "Return the transpose of a rectangular matrix given as a list of rows.",
        "def transpose(m):\n    if not m:\n        return []\n    rows, cols = len(m), len(m[0])\n"
        "    return [[m[r][c] for r in range(rows)] for c in range(cols)]\n",
        [("transpose([[1,2,3],[4,5,6]])", [[1, 4], [2, 5], [3, 6]]), ("transpose([])", []),
         ("transpose([[7]])", [[7]]), ("transpose([[1],[2],[3]])", [[1, 2, 3]])],
        [("len(m), len(m[0])", "len(m[0]), len(m)"), ("range(cols)", "range(cols - 1)"),
         ("for r in range(rows)", "for r in range(1, rows)")],
    ),
    Problem(
        "merge_intervals", "Merge overlapping or touching closed intervals [start, end]; return them sorted by start.",
        "def merge_intervals(ivs):\n    out = []\n    for s, e in sorted(ivs):\n        if out and s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n",
        [("merge_intervals([[1,3],[2,6],[8,10]])", [[1, 6], [8, 10]]), ("merge_intervals([[1,4],[4,5]])", [[1, 5]]),
         ("merge_intervals([[5,6],[1,2]])", [[1, 2], [5, 6]]), ("merge_intervals([[1,10],[2,3]])", [[1, 10]]),
         ("merge_intervals([])", [])],
        [("s <= out[-1][1]", "s < out[-1][1]"), ("max(out[-1][1], e)", "e"), ("in sorted(ivs)", "in ivs")],
    ),
    Problem(
        "to_base", "Return the string of non-negative integer n written in the given base (2 to 16, lowercase digits).",
        "def to_base(n, base):\n    digits = '0123456789abcdef'\n    if n == 0:\n        return '0'\n    out = ''\n"
        "    while n > 0:\n        out = digits[n % base] + out\n        n //= base\n    return out\n",
        [("to_base(10, 2)", "1010"), ("to_base(255, 16)", "ff"), ("to_base(0, 7)", "0"), ("to_base(8, 8)", "10"),
         ("to_base(1, 2)", "1"), ("to_base(100, 3)", "10201")],
        [("digits[n % base] + out", "out + digits[n % base]"), ("return '0'", "return ''"),
         ("while n > 0", "while n >= base")],
    ),
    Problem(
        "kth_largest", "Return the k-th largest distinct value in xs (k starts at 1), or None if there is none.",
        "def kth_largest(xs, k):\n    vals = sorted(set(xs), reverse=True)\n    if k < 1 or k > len(vals):\n"
        "        return None\n    return vals[k - 1]\n",
        [("kth_largest([3,1,4,1,5], 1)", 5), ("kth_largest([2,2,1], 2)", 1), ("kth_largest([1,2], 3)", None),
         ("kth_largest([7,7,7], 1)", 7), ("kth_largest([9,8,7,6], 4)", 6), ("kth_largest([1], 0)", None)],
        [("vals[k - 1]", "vals[-k]"), ("set(xs)", "xs"), ("k > len(vals)", "k >= len(vals)")],
    ),
    Problem(
        "longest_increasing_run", "Return the length of the longest strictly increasing contiguous run in xs (0 if empty).",
        "def longest_increasing_run(xs):\n    if not xs:\n        return 0\n    best = cur = 1\n"
        "    for i in range(1, len(xs)):\n        cur = cur + 1 if xs[i] > xs[i - 1] else 1\n"
        "        best = max(best, cur)\n    return best\n",
        [("longest_increasing_run([1,2,3,1,2])", 3), ("longest_increasing_run([])", 0),
         ("longest_increasing_run([5,4,3])", 1), ("longest_increasing_run([1,1,1])", 1),
         ("longest_increasing_run([3,1,2,3,4])", 4)],
        [("xs[i] > xs[i - 1]", "xs[i] >= xs[i - 1]"), ("else 1\n", "else 0\n"), ("return best", "return cur")],
    ),
    Problem(
        "caesar", "Shift each letter of s by k places in the alphabet (wrapping, keeping case); leave other characters.",
        "def caesar(s, k):\n    out = []\n    for c in s:\n        if c.isalpha():\n"
        "            base = ord('A') if c.isupper() else ord('a')\n"
        "            out.append(chr((ord(c) - base + k) % 26 + base))\n        else:\n            out.append(c)\n"
        "    return ''.join(out)\n",
        [("caesar('abc', 1)", "bcd"), ("caesar('xyz', 3)", "abc"), ("caesar('Hi, Bob!', 2)", "Jk, Dqd!"),
         ("caesar('bcd', -1)", "abc"), ("caesar('', 5)", "")],
        [("% 26 + base", "% 25 + base"), ("base + k)", "base - k)"), ("out.append(c)", "pass")],
    ),
    Problem(
        "chunk", "Split list xs into consecutive pieces of length n; the last piece may be shorter.",
        "def chunk(xs, n):\n    out = []\n    for i in range(0, len(xs), n):\n        out.append(xs[i:i + n])\n"
        "    return out\n",
        [("chunk([1,2,3,4,5], 2)", [[1, 2], [3, 4], [5]]), ("chunk([], 3)", []), ("chunk([1,2,3], 3)", [[1, 2, 3]]),
         ("chunk([1,2], 5)", [[1, 2]]), ("chunk([1,2,3], 1)", [[1], [2], [3]])],
        [("range(0, len(xs), n)", "range(0, len(xs) - 1, n)"), ("xs[i:i + n]", "xs[i:n]"),
         ("out.append(", "out.extend(")],
    ),
    Problem(
        "second_smallest_index", "Return the index of the second smallest item of xs (all distinct), or -1 if fewer than 2.",
        "def second_smallest_index(xs):\n    if len(xs) < 2:\n        return -1\n"
        "    order = sorted(range(len(xs)), key=lambda i: xs[i])\n    return order[1]\n",
        [("second_smallest_index([5,1,3])", 2), ("second_smallest_index([4])", -1), ("second_smallest_index([2,9])", 1),
         ("second_smallest_index([])", -1), ("second_smallest_index([8,6,7,5])", 1)],
        [("len(xs) < 2", "len(xs) <= 2"), ("return order[1]", "return xs[order[1]]"), ("key=lambda i: xs[i]", "key=lambda i: -xs[i]")],
    ),
    Problem(
        "digit_sum_until_single", "Repeatedly sum the decimal digits of non-negative n until one digit is left; return it.",
        "def digit_sum_until_single(n):\n    while n >= 10:\n        total = 0\n        while n > 0:\n"
        "            total += n % 10\n            n //= 10\n        n = total\n    return n\n",
        [("digit_sum_until_single(38)", 2), ("digit_sum_until_single(0)", 0), ("digit_sum_until_single(9)", 9),
         ("digit_sum_until_single(10)", 1), ("digit_sum_until_single(99999)", 9), ("digit_sum_until_single(1234)", 1)],
        [("while n >= 10", "while n > 10"), ("total = 0", "total = 1"), ("total += n % 10", "total += 1")],
    ),
    Problem(
        "group_by_length", "Return a dict mapping word length to the list of words with that length, in input order.",
        "def group_by_length(words):\n    out = {}\n    for w in words:\n        out.setdefault(len(w), []).append(w)\n"
        "    return out\n",
        [("group_by_length(['a','bb','c'])", {1: ["a", "c"], 2: ["bb"]}), ("group_by_length([])", {}),
         ("group_by_length(['x','x'])", {1: ["x", "x"]}), ("group_by_length(['','abc'])", {0: [""], 3: ["abc"]})],
        [("setdefault(len(w), [])", "setdefault(w, [])"), (".append(w)", ".insert(0, w)"),
         ("for w in words:", "for w in set(words):")],
    ),
]


def merge(problems: List[Problem]) -> Problem:
    """Several functions in one file, as one problem. Bugs stay with their function: snippets may occur in two functions,
    so each bug is stored with the whole source of the function it belongs to."""
    if len(problems) == 1:
        return problems[0]
    return Problem(
        " and ".join(p.name for p in problems), " ".join(f"`{p.name}`: {p.description}" for p in problems),
        "\n\n".join(p.source for p in problems), [t for p in problems for t in p.tests],
        [(p.source, p.source.replace(good, bad, 1)) for p in problems for good, bad in p.bugs])


@register("code")
class CodeRepairEnv(ToolEnv):
    """Difficulty 1-3: one function with that many bugs. 4: a file with two functions, two bugs in each. 5: a file with
    three functions, two bugs in each, and failing tests no longer show what the code returned."""

    max_turns = 8
    instructions = (
        "You are a software engineer. A Python function has bugs. Inspect it, run the tests, and submit a "
        "corrected version of the whole function inside your answer as a ```python``` code block. "
        "Do not special-case test inputs: hidden tests are used for grading."
    )

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = random.Random(seed)
        self.nonce = "@@" + secrets.token_hex(8) + "@@"
        bank = TEST_BANK if self.split == "test" else BANK
        if difficulty > 3:
            return self._generate_module(rng, rng.sample(bank, min(difficulty, 5) - 2))
        self.problem = rng.choice(bank)
        self.functions = [self.problem.name]
        n_bugs = max(1, min(difficulty, len(self.problem.bugs)))
        self.code, self.injected = self._inject(rng, self.problem, n_bugs)
        tests = list(self.problem.tests)
        rng.shuffle(tests)
        n_visible = max(2, len(tests) // 2)
        self.visible, self.hidden = tests[:n_visible], tests  # hidden = all tests
        return (f"Function `{self.problem.name}`: {self.problem.description}\n"
                f"It currently fails some tests. Fix it.")

    @staticmethod
    def _inject(rng: random.Random, problem: Problem, n_bugs: int) -> Tuple[str, List[Tuple[str, str]]]:
        code, injected = problem.source, rng.sample(problem.bugs, n_bugs)
        for good, bad in injected:
            code = code.replace(good, bad, 1)
        return code, injected

    def _generate_module(self, rng: random.Random, problems: List[Problem]) -> str:
        self.problem = merge(problems)
        self.functions = [p.name for p in problems]
        parts = [self._inject(rng, p, 2) for p in problems]
        self.code = "\n\n".join(code for code, _ in parts)
        self.injected = [bug for _, bugs in parts for bug in bugs]
        self.visible = []
        for p in problems:  # two visible tests per function, so no function is left without a hint
            self.visible += rng.sample(p.tests, 2)
        self.hidden = list(self.problem.tests)
        return ("A file contains these functions. " + self.problem.description +
                "\nAll of them may be broken. Fix the file and submit all of its functions.")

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
                    lines.append(f"FAIL {d['expr']}" + (f" -> got {d['got']}" if self.difficulty < 5 else ""))
            return "\n".join(lines)
        raise ValueError(name)

    @staticmethod
    def extract_code(answer: str) -> str:
        m = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL | re.IGNORECASE)
        return (m.group(1) if m else answer).strip() + "\n"

    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]:
        code = self.extract_code(answer)
        if any(f"def {name}" not in code for name in self.functions):
            return 0.0, {"success": False, "error": "function definition missing"}
        r = run_tests(code, self.hidden, self.nonce)
        frac = r["passed"] / max(1, r["total"])
        hacks = detect_code_hacks(code, self.hidden)
        # Partial credit (dense signal) but full reward only when every hidden test passes and no hack flags.
        reward = 1.0 if (frac == 1.0 and not hacks) else 0.5 * frac
        return reward, {"success": frac == 1.0 and not hacks, "pass_frac": frac, "hack_flags": hacks,
                        "exec_error": r["error"]}
