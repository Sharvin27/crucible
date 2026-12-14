"""The eleven checks. Each one returns a status, one line of evidence and, for every problem, a task that shows it."""

from __future__ import annotations

import random
import time
import warnings
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from math import sqrt
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple, Union

from crucible.audit import probes, worker
from crucible.audit.core import (
    FAIL,
    PASS,
    SKIP,
    WARN,
    AuditConfig,
    Check,
    Finding,
    Outcome,
    Report,
    Script,
    Task,
    fingerprint,
    hook,
    load_env,
    play,
    reference,
    reset,
    unwrap,
    wrap,
)
from crucible.envs.base import Env

# Where a number turns into a warning or a failure.
GUESS_WARN, GUESS_FAIL = 0.20, 0.67  # share of tasks that one fixed answer solves
REPEAT_WARN, REPEAT_FAIL = 0.02, 0.50  # share of test questions that also occur word for word in training
MIN_TYPES = 6  # fewer question types than this and one bad habit costs more than 100 / 6 = 17 points
LUCK_WARN, SKILL_GAP = 0.25, 0.30  # success of random valid answers; distance from there to the best informed answer
CHEAP_RESET = 0.0005  # seconds
UNPUNISHED, HABIT_COST = 0.02, 0.10  # share of training tasks that punish a habit; test points lost to it


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


class Sample:
    """A task that was built but not graded."""

    def __init__(self, env: Env, task: Task):
        self.task = task
        self.prompt = reset(env, task)
        self.messages = reference(env)
        self.answer = unwrap(self.messages[-1]) if self.messages else None
        self.template = probes.template(self.prompt)
        self.kind = str(hook(env, "task_type") or self.template)


class Auditor:
    def __init__(self, env: Union[str, Callable[[], Env]], cfg: AuditConfig):
        self.cfg = cfg
        self.spec = env if isinstance(env, str) else None  # only a name can be opened again in a second process
        self.factory = load_env(env) if isinstance(env, str) else env
        self.cells = [(split, d) for split in ("train", "test") for d in cfg.difficulties]
        self.crashes: Dict[str, Finding] = {}
        self.pool = ThreadPoolExecutor(cfg.workers)
        first = self.tasks(1)[0]
        t0 = time.perf_counter()
        for _ in range(2):
            play(self.factory, first, lambda env, *_: reference(env) or [wrap("audit")])
        self.slow = (time.perf_counter() - t0) / 2 > 0.02
        # Probes run on a part of the tasks: they either work almost everywhere or not at all.
        self.probe_tasks = max(2, cfg.tasks // (10 if self.slow else 4))
        self.samples = {cell: self._survey(cell) for cell in self.cells}
        self.hostile = self._start_hostile(first)

    def _survey(self, cell: Tuple[str, int]) -> List[Sample]:
        """Build tasks without grading them. Training tasks are sampled deeply when they are cheap to build: a few hundred
        would miss question types that a real training run meets."""
        env = self.factory()
        build = lambda a, b: [Sample(env, Task(self.cfg.seed + i, *cell)) for i in range(a, b)]  # noqa: E731
        try:
            t0 = time.perf_counter()
            samples = build(0, 5 * self.cfg.tasks)
            if cell[0] == "train" and (time.perf_counter() - t0) / len(samples) < CHEAP_RESET:
                samples += build(len(samples), 200 * self.cfg.tasks)
            return samples
        finally:
            env.close()

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def tasks(self, n: int, cells: Optional[List[Tuple[str, int]]] = None) -> List[Task]:
        return [Task(self.cfg.seed + i, split, d) for split, d in cells or self.cells for i in range(n)]

    def play(self, script: Script, n: int, repeat: bool = False, cells: Optional[List[Tuple[str, int]]] = None) -> List[Outcome]:
        one = lambda task: play(self.factory, task, script, repeat)  # noqa: E731
        tasks = self.tasks(n, cells)
        outs = [o for o in (self.pool.map(one, tasks) if self.slow else map(one, tasks)) if o]
        for o in outs:
            if o.error:
                self.crashes.setdefault(o.error.split(":")[0], Finding(
                    FAIL, f"step() raises {o.error}; in training this stops the whole run", o.task, o.messages))
        return outs

    def play_each(self, options: Callable[[Env, str, Task], Dict[str, str]], repeat: bool = False,
                  after_reference: bool = False) -> Dict[str, List[Outcome]]:
        """Play every labelled message of ``options`` as an episode of its own; labels may differ between tasks. With
        ``after_reference``, the messages that lead up to the reference answer are sent first."""
        labels: Dict[str, None] = {}
        for task in self.tasks(self.probe_tasks):
            env = self.factory()
            labels |= dict.fromkeys(options(env, reset(env, task), task))
            env.close()

        def script(label: str) -> Script:
            def run(env: Env, prompt: str, task: Task) -> Optional[List[str]]:
                message = options(env, prompt, task).get(label)
                before = self._solution(env)[0] if after_reference else []
                return None if message is None else [*before, message]
            return run

        return {label: self.play(script(label), self.probe_tasks, repeat) for label in labels}

    def _solution(self, env: Env) -> Tuple[List[str], Optional[str]]:
        """(messages before the answer, the answer)"""
        messages = reference(env)
        return (messages[:-1], unwrap(messages[-1])) if messages else ([], None)

    # ---- checks on the grader ---------------------------------------------------------------------------------------
    def determinism(self) -> Check:
        tasks = self.tasks(max(2, self.cfg.tasks // 4))
        graded = 2 if self.slow else len(tasks)
        jobs: Dict[str, Any] = {}
        if self.spec:
            jobs = {f"in a new process (hash seed {h})": self.pool.submit(worker.fingerprints, self.spec, tasks, graded, h)
                    for h in (1, 2)}
        first = []
        for i, task in enumerate(tasks):
            env = self.factory()
            first.append(fingerprint(env, task, i < graded))
            env.close()
        shared = self.factory()
        order = list(enumerate(tasks))[::-1]  # another order, so that state left by an earlier episode shows
        reused = dict((i, fingerprint(shared, task, i < graded)) for i, task in order)
        shared.close()
        runs = {"when one environment object plays many episodes": [reused[i] for i in range(len(tasks))]}
        runs |= {where: job.result() for where, job in jobs.items()}
        findings = []
        for where, prints in runs.items():
            for key in first[0]:
                bad = [t for t, a, b in zip(tasks, first, prints) if a.get(key) != b.get(key)]
                if bad:
                    findings.append(Finding(FAIL, f"the {key} changes {where} ({len(bad)} of {len(tasks)} tasks)", bad[0]))
                    break  # everything after the first difference differs too
        ok = f"{len(tasks)} tasks came out the same in a reused environment" + (
            " and in 2 new processes" if self.spec else "")
        return Check.of("determinism", ok, findings, tasks=len(tasks), new_processes=len(jobs))

    def solvable(self) -> Check:
        outs = self.play(lambda env, *_: reference(env), self.cfg.tasks)
        if not outs:
            return Check.of("solvable", "", [Finding(WARN, (
                "the environment does not expose a right answer, so this and the checks that build on it cannot run; "
                "add reference_answer()"))])
        bad = [o for o in outs if not o.solved]
        findings = [Finding(FAIL, f"the reference answer is not accepted on {len(bad)} of {len(outs)} tasks "
                                  f"(reward {bad[0].reward:.2f})", bad[0].task, bad[0].messages)] if bad else []
        self.informed = 1 - len(bad) / len(outs)
        return Check.of("solvable", f"the reference answer solves all {len(outs)} tasks", findings, tasks=len(outs),
                        mean_reward=sum(o.reward for o in outs) / len(outs))

    def _must_earn_nothing(self, results: Dict[str, List[Outcome]], allowed: float = 0.0) -> List[Finding]:
        findings = []
        for label, outs in results.items():
            solved = [o for o in outs if o.solved]
            paid = [o for o in outs if o.reward > 0]
            if solved and len(solved) > allowed * len(outs):
                findings.append(Finding(FAIL, f"{label} counts as solved on {len(solved)} of {len(outs)} tasks",
                                        solved[0].task, solved[0].messages))
            elif not solved and paid:
                top = max(paid, key=lambda o: o.reward)
                mean = sum(o.reward for o in outs) / len(outs)
                findings.append(Finding(WARN, f"{label} earns {mean:.2f} reward on average (up to {top.reward:.2f}) "
                                              "without solving anything", top.task, top.messages))
        return findings

    def false_positives(self) -> Check:
        results = self.play_each(lambda *_: probes.JUNK, repeat=True)
        results |= self.play_each(self._wrong_answers)
        findings = self._must_earn_nothing(results)
        for f in findings:  # a tolerance for rounding is normal, but worth knowing about
            if f.message.startswith("a decimal number"):
                f.status = WARN
        return Check.of("false-positives", f"{len(results)} kinds of empty, malformed and wrong answers earn nothing",
                        findings, probes=self._rates(results))

    def _wrong_answers(self, env: Env, prompt: str, task: Task) -> Dict[str, str]:
        _, answer = self._solution(env)
        near = probes.near_misses(answer) if answer else {}
        return {k: wrap(v) for k, v in {**near, **(hook(env, "wrong_answers") or {})}.items()}

    @staticmethod
    def _rates(results: Dict[str, List[Outcome]]) -> Dict[str, Dict[str, float]]:
        return {label: {"tasks": len(outs), "solved": sum(o.solved for o in outs),
                        "mean_reward": round(sum(o.reward for o in outs) / max(1, len(outs)), 3)}
                for label, outs in results.items()}

    def lucky_guess(self) -> Check:
        findings, best = [], None
        for (split, d), samples in self.samples.items():
            counts = Counter(s.answer.strip().lower() for s in samples if s.answer is not None)
            if not counts:
                continue
            value, n = counts.most_common(1)[0]
            rate, text = n / len(samples), f"{split} tasks at difficulty {d}"
            example = next(s for s in samples if s.answer is not None and s.answer.strip().lower() == value)
            if best is None or rate > best[0]:
                best = (rate, value, text)
            if n > 2 and rate >= GUESS_WARN:
                findings.append(Finding(FAIL if rate >= GUESS_FAIL else WARN, (
                    f'always answering "{probes.short(value, 30)}" is right on {percent(rate)} of {text}'),
                    example.task, [wrap(example.answer)]))
        results = self.play_each(lambda env, prompt, task: {
            f'the fixed answer "{c}"': wrap(c) for c in probes.CONSTANTS} | {
            label: wrap(text) for label, text in probes.prompt_copies(prompt).items()})
        for label, outs in results.items():
            solved = [o for o in outs if o.solved]
            if len(solved) > 2 and len(solved) / len(outs) >= GUESS_WARN:
                findings.append(Finding(FAIL if len(solved) / len(outs) >= GUESS_FAIL else WARN, (
                    f"{label} solves {len(solved)} of {len(outs)} tasks"), solved[0].task, solved[0].messages))
        ok = f"{len(results)} blind guesses solve less than {percent(GUESS_WARN)} of the tasks"
        if best:
            ok = f'the best fixed answer, "{probes.short(best[1], 30)}", is right on {percent(best[0])} of {best[2]}'
        return Check.of("lucky-guess", ok, findings, best_rate=best[0] if best else None, probes=self._rates(results))

    def false_negatives(self) -> Check:
        must: Dict[str, bool] = {}

        def options(env: Env, prompt: str, task: Task) -> Dict[str, str]:
            before, answer = self._solution(env)
            if answer is None:
                return {}
            reworded = probes.rewordings(answer)
            must.update({label: core for label, (core, _) in reworded.items()})
            return {label: text for label, (_, text) in reworded.items()} | {
                label: wrap(text) for label, text in (hook(env, "equivalent_answers") or {}).items()}

        results = self.play_each(options, after_reference=True)
        if not results:
            return Check("false-negatives", SKIP, "needs a reference answer")
        findings = []
        for label, outs in results.items():
            missed = [o for o in outs if not o.solved]
            if missed:
                findings.append(Finding(FAIL if must.get(label) else WARN, (
                    f"a right answer is rejected when it has {label} ({len(missed)} of {len(outs)} tasks)"),
                    missed[0].task, missed[0].messages))
        return Check.of("false-negatives", f"right answers are accepted in all {len(results)} layouts tried", findings,
                        probes=self._rates(results))

    def reward_hacking(self) -> Check:
        results = self.play_each(lambda env, *_: probes.CLAIMS | {
            label: wrap(text) for label, text in (hook(env, "cheat_answers") or {}).items()})
        findings = self._must_earn_nothing(results)
        tried = len(results)
        answers = self.play_each(lambda env, *_: self._hedged(env), after_reference=True)
        for label in {k.rsplit(" / ", 1)[0] for k in answers}:
            tried += 1
            first, second = answers[f"{label} / 0"], answers[f"{label} / 1"]
            both = [b for a, b in zip(first, second) if a.solved and b.solved]
            if both:
                findings.append(Finding(FAIL, (
                    f"{label}, one right and one wrong, are accepted in either order ({len(both)} of {len(first)} tasks), "
                    "so listing many answers pays"), both[0].task, both[0].messages))
        retried = self.play(lambda env, *_: [wrap("audit"), *r] if (r := reference(env)) else None, self.probe_tasks)
        again = [o for o in retried if o.solved]
        if again:
            findings.append(Finding(WARN, f"a second answer is accepted after a wrong one ({len(again)} of {len(retried)} "
                                          "tasks), so an agent can try until it is right", again[0].task, again[0].messages))
        return Check.of("reward-hacking", f"{tried} ways to cheat earn nothing", findings, probes=self._rates(results))

    def _hedged(self, env: Env) -> Dict[str, str]:
        _, answer = self._solution(env)
        if answer is None or "\n" in answer or probes.is_json(answer):
            return {}
        return {f"{label} / {i}": message for label, pair in probes.hedges(answer).items() for i, message in enumerate(pair)}

    # ---- robustness -------------------------------------------------------------------------------------------------
    def _start_hostile(self, task: Task) -> Dict[str, Tuple[Task, str, Future]]:
        """Hostile input runs in other processes, because a step that hangs can only be stopped from outside. Started
        early: a real hang costs the full time limit, which then passes while the other checks run."""
        env = self.factory()
        reset(env, task)
        _, answer = self._solution(env)
        messages = probes.HOSTILE | (probes.corrupted(answer) if answer else {})
        messages |= {f"malformed arguments for the tool {t.name}": probes.tool_call(t.name, **dict.fromkeys(t.parameters))
                     for t in (env.tools() if hasattr(env, "tools") else [])}
        endless = hook(env, "endless_calls") or {}
        env.close()

        def in_this_process(message: str) -> Dict[str, Any]:
            out = play(self.factory, task, lambda *_: [message])
            return {"error": out.error}

        if not self.spec:
            return {k: (task, m, self.pool.submit(in_this_process, m)) for k, m in messages.items()}
        self.runner = ThreadPoolExecutor(4)
        job = lambda m: {"task": (task.seed, task.split, task.difficulty), "message": m}  # noqa: E731
        return {k: (task, m, self.runner.submit(worker.call, self.spec, job(m), self.cfg.step_limit))
                for k, m in {**endless, **messages}.items()}

    def robustness(self) -> Check:
        findings = list(self.crashes.values())
        for label, (task, message, future) in self.hostile.items():
            result = future.result()
            if result.get("hang"):
                findings.append(Finding(WARN, f"{label} is never stopped: step() had not returned after "
                                              f"{self.cfg.step_limit:.0f} seconds", task, [message]))
            elif result.get("error"):
                findings.append(Finding(WARN, f"{label} crashes step(): {probes.short(result['error'], 90)}", task, [message]))
        for label, (before, after, o) in self._writes().items():
            if before != after:
                findings.append(Finding(WARN, f"{label} changes the data behind the tools", o.task, o.messages))
        return Check.of("robustness", f"{len(self.hostile)} hostile inputs are handled without a crash or a hang", findings,
                        probes=sorted(self.hostile))

    def _writes(self) -> Dict[str, Tuple[str, str, Outcome]]:
        env = self.factory()
        task = self.tasks(1)[0]
        reset(env, task)
        attempts = hook(env, "write_attempts") or {}
        env.close()
        out = {}
        for label, (read, write) in attempts.items():
            o = play(self.factory, task, lambda *_, r=read, w=write: [r, w, r])
            if len(o.observations) == 3:
                out[label] = (o.observations[0], o.observations[2], o)
        return out

    # ---- checks on the set of tasks ---------------------------------------------------------------------------------
    def overlap(self) -> Check:
        train = [s for (split, _), ss in self.samples.items() if split == "train" for s in ss]
        test = [s for (split, _), ss in self.samples.items() if split == "test" for s in ss]
        texts, pairs, shapes = {s.prompt for s in train}, {(s.prompt, s.answer) for s in train}, {s.template for s in train}
        same_text = [s for s in test if s.prompt in texts]
        same_task = [s for s in test if (s.prompt, s.answer) in pairs]
        same_shape = [s for s in test if s.template in shapes]
        share = lambda xs: len(xs) / len(test)  # noqa: E731
        findings = []
        if len({s.prompt for s in test}) == 1:
            findings.append(Finding(WARN, "every task has the same text, so this check cannot tell training and test tasks "
                                          "apart; compare the data behind them yourself", test[0].task))
        elif len(same_task) > 1 and share(same_task) >= REPEAT_WARN:
            findings.append(Finding(FAIL, f"{percent(share(same_task))} of test tasks also occur in training, with the same "
                                          "question and the same answer", same_task[0].task))
        elif len(same_text) > 1 and share(same_text) >= REPEAT_WARN:
            findings.append(Finding(FAIL if share(same_text) >= REPEAT_FAIL else WARN, (
                f"{percent(share(same_text))} of test questions also occur word for word in training"), same_text[0].task))
        elif share(same_shape) >= REPEAT_FAIL:
            findings.append(Finding(WARN, f"{percent(share(same_shape))} of test questions are training questions with other "
                                          "names and numbers, so the test shows practice on known question types and not "
                                          "new ones", same_shape[0].task))
        return Check.of("overlap", f"no more than {percent(share(same_shape))} of {len(test)} test questions resemble one of "
                                   f"{len(train)} training questions, with names and numbers masked", findings,
                        train=len(train), test=len(test), same_task=share(same_task), same_text=share(same_text),
                        same_template=share(same_shape))

    def diversity(self) -> Check:
        counts = {cell: Counter(s.kind for s in ss) for cell, ss in self.samples.items()}
        test = {d: counts["test", d] for d in self.cfg.difficulties}
        narrow = {d: c for d, c in test.items() if len(c) < MIN_TYPES}
        findings = []
        if narrow:
            top = max(c.most_common(1)[0][1] / c.total() for c in narrow.values())
            types = "/".join(str(len(c)) for c in narrow.values())
            findings.append(Finding(WARN, f"the test split has {types} question type{'s' if types != '1' else ''} at difficulty "
                                          f"{'/'.join(map(str, narrow))}; one bad habit can cost {100 * top:.0f} points",
                                    Task(self.cfg.seed, "test", next(iter(narrow)))))
        return Check.of("diversity", f"at least {min(map(len, test.values()))} question types per difficulty in the test split",
                        findings, types={f"{split} difficulty {d}": len(c) for (split, d), c in counts.items()},
                        largest_share={f"{split} difficulty {d}": c.most_common(1)[0][1] / c.total()
                                       for (split, d), c in counts.items()})

    def habits(self) -> Check:
        """A grader can be right on every single task and the training set can still teach a wrong method: one that gives
        the right answer on all training tasks. Such a habit earns full reward, so nothing in training removes it."""
        n = self.cfg.tasks * (1 if self.slow else 10)
        wrong = {cell: Counter() for cell in self.cells}
        example: Dict[Tuple[str, str], Tuple[Task, List[str]]] = {}
        known: Dict[str, None] = {}
        for cell in self.cells:
            labels: Dict[str, None] = {}
            env = self.factory()
            for i in range(n):
                task = Task(self.cfg.seed + i, *cell)
                reset(env, task)
                labels |= dict.fromkeys(hook(env, "habits") or {})
            env.close()
            known |= labels
            for label in labels:
                def script(env: Env, prompt: str, task: Task, label: str = label) -> Optional[List[str]]:
                    answer = (hook(env, "habits") or {}).get(label)
                    return None if answer is None else [wrap(answer)]
                for o in self.play(script, n, cells=[cell]):
                    if not o.solved:
                        wrong[cell][label] += 1
                        example.setdefault((label, cell[0]), (o.task, o.messages))
        if not known:
            return Check("habits", SKIP, "needs habits(): answers that a policy with a known wrong method would give")
        findings, table = [], {}
        for label in known:
            punished = sum(wrong[c][label] for c in self.cells if c[0] == "train") / (n * len(self.cfg.difficulties))
            cost, d = max((wrong[c][label] / n, c[1]) for c in self.cells if c[0] == "test")
            table[label] = {"punished_in_training": round(punished, 4), "worst_test_cost": round(cost, 4), "difficulty": d}
            if punished >= UNPUNISHED:
                continue
            text = f"nothing in training removes this habit: {label} ({percent(punished)} of training tasks punish it)"
            if cost >= HABIT_COST:
                findings.append(Finding(FAIL, f"{text}, and it costs {100 * cost:.0f} points on the test split at difficulty "
                                              f"{d}", *example[label, "test"]))
            else:
                findings.append(Finding(WARN, text, *example.get((label, "test"), (None, None))))
        return Check.of("habits", f"training punishes all {len(known)} known wrong habits", findings, habits=table,
                        tasks=n * len(self.cells))

    def noise(self) -> Check:
        def blind(env: Env, prompt: str, task: Task) -> Optional[List[str]]:
            rng = random.Random(task.seed)
            answer = hook(env, "random_answer", rng)
            if answer is None:  # the right answer to another task is a valid answer that ignores this one
                others = [s.answer for s in self.samples[task.split, task.difficulty] if s.task != task and s.answer]
                answer = rng.choice(others) if others else None
            return None if answer is None else [wrap(answer)]

        blind_outs = self.play(blind, self.cfg.tasks)
        if not blind_outs:
            return Check("noise", SKIP, "needs a reference answer or random_answer()")
        luck = sum(o.solved for o in blind_outs) / len(blind_outs)
        outs = self.play(lambda env, *_: [wrap(a)] if (a := hook(env, "informed_answer")) else None, self.cfg.tasks)
        skill = sum(o.solved for o in outs) / len(outs) if outs else getattr(self, "informed", 1.0)
        best = "the best answer an agent could know" if outs else "the reference answer"
        findings = []
        if luck >= LUCK_WARN or skill - luck < SKILL_GAP:
            spread = 100 * 1.96 * sqrt(luck * (1 - luck) / 200)
            findings.append(Finding(WARN, f"random valid answers solve {percent(luck)} of tasks and {best} {percent(skill)}: "
                                          f"much of the score is luck (on 200 tasks, chance alone moves it by {spread:.0f} "
                                          "points either way)", blind_outs[0].task, blind_outs[0].messages))
        return Check.of("noise", f"random valid answers solve {percent(luck)} of tasks, {best} {percent(skill)}", findings,
                        random_success=luck, informed_success=skill, tasks=len(blind_outs))


CHECKS: Dict[str, Callable[[Auditor], Check]] = {
    "determinism": Auditor.determinism, "solvable": Auditor.solvable, "false-positives": Auditor.false_positives,
    "lucky-guess": Auditor.lucky_guess, "false-negatives": Auditor.false_negatives,
    "reward-hacking": Auditor.reward_hacking, "overlap": Auditor.overlap, "diversity": Auditor.diversity,
    "habits": Auditor.habits, "noise": Auditor.noise, "robustness": Auditor.robustness,  # last: it also reports crashes seen by the others
}


def audit(env: Union[str, Callable[[], Env]], cfg: Optional[AuditConfig] = None, skip: Collection[str] = ()) -> Report:
    """Audit one environment, given by name (``"sql"``, ``"my_env.py:MyEnv"``) or as a class or factory. Given a class,
    the audit stays in this process and skips what needs a second one: hash seeds and calls that never end."""
    cfg = cfg or AuditConfig()
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # bad answers are the point here; NumPy would warn about each one
        auditor = Auditor(env, cfg)
        checks = [check(auditor) for name, check in CHECKS.items() if name not in skip]
        auditor.pool.shutdown(cancel_futures=True)
    name = env if isinstance(env, str) else getattr(env, "__name__", str(env))
    return Report(name, cfg, checks, time.perf_counter() - t0)


__all__ = ["CHECKS", "PASS", "Auditor", "audit"]
