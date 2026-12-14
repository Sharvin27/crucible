"""Math problems for difficulty 4 and 5: several ideas per problem instead of a longer chain of additions.

Every builder returns (question, answer, mistakes). ``mistakes`` maps a wrong method to the number it gives. A problem is
only asked when none of those numbers passes as the right answer, so a wrong method is never rewarded by luck. The test
problems are other question types, but every wrong method they can catch is also punished by some training problem
(``crucible audit math --difficulties 4 5`` checks this).
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Tuple

from crucible.rewards.verifiers import match_answer

Problem = Tuple[str, float, Dict[str, float]]


def _discount_then_tax(r: random.Random) -> Problem:
    price, off, tax = r.randint(40, 400), r.randint(5, 40), r.randint(3, 25)
    return (f"A jacket costs ${price}. The shop takes {off}% off and then adds {tax}% tax to the reduced price. "
            "What is the final price in dollars? Round to 2 decimals.",
            round(price * (1 - off / 100) * (1 + tax / 100), 2),
            {"adds percentages of different amounts": round(price * (1 - (off - tax) / 100), 2),
             "gets the direction of an effect wrong": round(price * (1 + off / 100) * (1 + tax / 100), 2)})


def _price_before_cut(r: random.Random) -> Problem:
    off, old = r.choice([10, 15, 20, 25, 30, 40]), 20 * r.randint(3, 40)
    new = old * (100 - off) // 100
    return (f"After a price cut of {off}%, a bike costs ${new}. What did it cost before the cut, in dollars?", old,
            {"takes the percentage of the wrong amount": new * (1 + off / 100)})


def _work_together(r: random.Random) -> Problem:
    a, b = r.sample(range(20, 121, 5), 2)
    return (f"One pump empties a pool in {a} minutes, a second pump empties it in {b} minutes. How many minutes do both "
            "pumps need together? Round to 2 decimals.", round(a * b / (a + b), 2),
            {"averages rates or times directly": round((a + b) / 2, 2), "halves the average": round((a + b) / 4, 2)})


def _round_trip_speed(r: random.Random) -> Problem:
    a, b = r.sample(range(20, 101, 5), 2)
    return (f"A driver goes to a town at {a} km/h and returns on the same road at {b} km/h. What is the average speed for "
            "the whole trip in km/h? Round to 2 decimals.", round(2 * a * b / (a + b), 2),
            {"averages rates or times directly": (a + b) / 2})


def _mixture(r: random.Random) -> Problem:
    (x, y), (p, q) = r.sample(range(2, 25), 2), r.sample(range(5, 90, 5), 2)
    return (f"{x} litres of juice with {p}% sugar are mixed with {y} litres of juice with {q}% sugar. What percentage of "
            "the mixture is sugar? Round to 2 decimals.", round((x * p + y * q) / (x + y), 2),
            {"averages without weights": (p + q) / 2, "answers a different question": round((x * p + y * q) / 100, 2)})


def _share_by_ratio(r: random.Random) -> Problem:
    a, b, c = r.sample(range(2, 12), 3)
    unit = r.randint(5, 60)
    return (f"Three partners share ${unit * (a + b + c)} in the ratio {a}:{b}:{c}. How many dollars do the first and the "
            "third partner get together?", unit * (a + c),
            {"gives one third to each": 2 * unit * (a + b + c) / 3})


def _fence(r: random.Random) -> Problem:
    gap, parts = r.randint(2, 9), r.randint(8, 60)
    return (f"A straight fence is {gap * parts} metres long and has a post every {gap} metres, with a post at both ends. How "
            "many posts does it have?", parts + 1, {"is off by one at the end": parts})


def _new_average(r: random.Random) -> Problem:
    n, mean, late = r.randint(4, 12), r.randint(40, 90), r.randint(10, 30)
    return (f"After {n} tests Omar has an average of {mean} points. In the next test he gets {mean - late} points. What is "
            "his average now? Round to 2 decimals.", round((n * mean + mean - late) / (n + 1), 2),
            {"averages without weights": mean - late / 2,
             "forgets that the count changed": round((n * mean + mean - late) / n, 2)})


def _t_growth(r: random.Random) -> Problem:
    n, p, years = 100 * r.randint(5, 90), r.randint(3, 30), r.randint(2, 4)
    return (f"A town has {n} inhabitants and grows by {p}% every year. How many inhabitants more than today will it have "
            f"after {years} years? Round to 2 decimals.", round(n * ((1 + p / 100) ** years - 1), 2),
            {"adds percentages of different amounts": round(n * years * p / 100, 2)})


def _t_leaking_tank(r: random.Random) -> Problem:
    a = r.randint(3, 12)
    b = a + r.randint(2, 15)
    return (f"A pipe fills a tank in {a} hours. A leak would empty the full tank in {b} hours. How many hours does it take "
            "to fill the empty tank while it leaks? Round to 2 decimals.", round(a * b / (b - a), 2),
            {"gets the direction of an effect wrong": round(a * b / (a + b), 2),
             "averages rates or times directly": (a + b) / 2})


def _t_removed_number(r: random.Random) -> Problem:
    n, mean = r.randint(5, 12), r.randint(20, 80)
    new = mean + r.choice([-4, -3, -2, 2, 3, 4])
    return (f"The average of {n} numbers is {mean}. One number is removed and the average of the others is {new}. Which "
            "number was removed?", n * mean - (n - 1) * new,
            {"averages without weights": mean - new, "forgets that the count changed": n * mean - n * new})


def _t_catching_up(r: random.Random) -> Problem:
    slow = r.randint(4, 12)
    fast, late = slow + r.randint(2, 12), r.randint(1, 5)
    return (f"A walker leaves at {slow} km/h. A cyclist follows {late} hours later on the same road at {fast} km/h. How many "
            "km from the start does the cyclist catch up? Round to 2 decimals.",
            round(fast * slow * late / (fast - slow), 2),
            {"leaves out one of the effects": slow * late,
             "answers a different question": round(slow * late / (fast - slow), 2)})


def _linear_system(r: random.Random) -> Problem:
    pen, book = r.sample(range(2, 30), 2)
    a, b, c, d = (r.randint(2, 9) for _ in range(4))
    while a * d == b * c:
        c, d = r.randint(2, 9), r.randint(2, 9)
    e, f = r.randint(2, 9), r.randint(2, 9)
    x, y = a * pen + b * book, c * pen + d * book
    return (f"{a} pens and {b} books cost ${x}. {c} pens and {d} books cost ${y}. How many dollars do {e} pens and {f} "
            "books cost?", e * pen + f * book,
            {"uses one price for both items": round((x + y) / (a + b + c + d) * (e + f), 2)})


def _divisible_but_not(r: random.Random) -> Problem:
    n, (a, b) = r.randint(200, 2000), r.sample([3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 2)
    c = r.choice([k for k in (2, 3, 5, 7, 11) if k not in (a, b)])
    count = sum((i % a == 0 or i % b == 0) and i % c != 0 for i in range(1, n + 1))
    return (f"How many whole numbers from 1 to {n} are divisible by {a} or by {b}, but not by {c}?", count,
            {"counts the same thing twice": n // a + n // b,
             "forgets the last condition": n // a + n // b - n // math.lcm(a, b)})


def _loan(r: random.Random) -> Problem:
    debt, rate, pay, months = 100 * r.randint(20, 90), r.randint(1, 5), 100 * r.randint(3, 9), r.randint(3, 5)
    left = float(debt)
    for _ in range(months):
        left = left * (1 + rate / 100) - pay
    return (f"You owe ${debt}. At the end of every month {rate}% interest is added to what you still owe, and then you pay "
            f"back ${pay}. How many dollars do you owe after {months} months? Round to 2 decimals.", round(left, 2),
            {"charges interest on the first amount only": round(debt * (1 + rate * months / 100) - pay * months, 2),
             "leaves out one of the effects": debt - pay * months,
             "pays before the interest is added": round(_pay_first(debt, rate, pay, months), 2)})


def _pay_first(debt: float, rate: int, pay: int, months: int) -> float:
    for _ in range(months):
        debt = (debt - pay) * (1 + rate / 100)
    return debt


def _ages(r: random.Random) -> Problem:
    b, n, times = r.randint(4, 15), r.randint(3, 20), r.randint(3, 6)
    gap = (times - 1) * b
    return (f"Maria is {times} times as old as her son and {gap} years older than he is. In {n} years, how old will Maria "
            f"be and how old will her son be? Give the product of the two ages.", (times * b + n) * (b + n),
            {"multiplies the ages of today": times * b * b, "ages only one person": (times * b + n) * b})


def _remainders(r: random.Random) -> Problem:
    a, b = r.choice([(5, 7), (4, 9), (7, 9), (5, 8), (7, 11), (8, 9), (9, 11)])
    x, low = r.randint(1, a * b - 1), r.randint(100, 900)
    ra, rb = x % a, x % b
    value = next(i for i in range(low + 1, low + a * b + 1) if i % a == ra and i % b == rb)
    return (f"What is the smallest whole number greater than {low} that leaves remainder {ra} when divided by {a} and "
            f"remainder {rb} when divided by {b}?", value,
            {"checks only one condition": next(i for i in range(low + 1, low + a + 1) if i % a == ra),
             "ignores the lower limit": next(i for i in range(0, a * b) if i % a == ra and i % b == rb)})


def _two_draws(r: random.Random) -> Problem:
    red, blue = r.randint(3, 12), r.randint(3, 12)
    n = red + blue
    return (f"A bag has {red} red and {blue} blue balls. Two balls are drawn without putting the first one back. What is the "
            "probability in percent that they have the same colour? Round to 2 decimals.",
            round(100 * (red * (red - 1) + blue * (blue - 1)) / (n * (n - 1)), 2),
            {"puts the first one back": round(100 * (red**2 + blue**2) / n**2, 2),
             "counts only one of the cases": round(100 * red * (red - 1) / (n * (n - 1)), 2)})


def _t_handshakes(r: random.Random) -> Problem:
    couples = r.randint(5, 30)
    people = 2 * couples
    return (f"{couples} couples meet at a party. Everybody shakes hands once with everybody else, except with their own "
            "partner. How many handshakes are there?", people * (people - 2) // 2,
            {"counts the same thing twice": people * (people - 2), "forgets the last condition": people * (people - 1) // 2})


def _t_snail(r: random.Random) -> Problem:
    up = r.randint(4, 12)
    down, depth = r.randint(1, up - 2), r.randint(30, 150)
    return (f"A snail sits at the bottom of a well that is {depth} metres deep. Every day it climbs {up} metres and every "
            f"night it slips back {down} metres. On which day does it reach the top?",
            max(1, math.ceil((depth - up) / (up - down)) + 1),
            {"is off by one at the end": math.ceil(depth / (up - down)),
             "leaves out one of the effects": math.ceil(depth / up)})


def _t_at_least_one(r: random.Random) -> Problem:
    p, k = r.randint(3, 30), r.randint(3, 6)
    return (f"Each lamp of a batch is broken with a probability of {p}%, independently of the others. You buy {k} lamps. What "
            "is the probability in percent that at least one of them is broken? Round to 2 decimals.",
            round(100 * (1 - (1 - p / 100) ** k), 2),
            {"adds percentages of different amounts": p * k,
             "answers a different question": round(100 * (1 - p / 100) ** k, 2)})


def _t_legs(r: random.Random) -> Problem:
    cows, hens, extra = r.randint(4, 30), r.randint(4, 30), r.randint(2, 9)
    spiders = cows + extra
    return (f"A farm has cows (4 legs), hens (2 legs) and spiders (8 legs). There are {cows + hens + spiders} animals with "
            f"{4 * cows + 2 * hens + 8 * spiders} legs in total, and there are {extra} more spiders than cows. How many hens "
            "are there?", hens, {"answers a different question": cows})


TRAIN: Dict[int, List[Callable[[random.Random], Problem]]] = {
    4: [_discount_then_tax, _price_before_cut, _work_together, _round_trip_speed, _mixture, _share_by_ratio,
        _fence, _new_average],
    5: [_linear_system, _divisible_but_not, _loan, _ages, _remainders, _two_draws],
}
TEST: Dict[int, List[Callable[[random.Random], Problem]]] = {  # question types that never occur in training
    4: [_t_growth, _t_leaking_tank, _t_removed_number, _t_catching_up],
    5: [_t_handshakes, _t_snail, _t_at_least_one, _t_legs],
}


def hard_problem(rng: random.Random, level: int, split: str) -> Tuple[str, float, Dict[str, float], str]:
    """(question, answer, mistakes, question type)"""
    build = rng.choice((TEST if split == "test" else TRAIN)[level])
    while True:
        question, gold, mistakes = build(rng)
        if gold != 0 and not any(match_answer(str(m), gold, "number") for m in mistakes.values()):
            return question, float(gold), mistakes, build.__name__.lstrip("_")
