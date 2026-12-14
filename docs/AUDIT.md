# Audit an environment before training on it

```bash
crucible audit sql                                         # built-in environment
crucible audit examples/unit_price_env.py                  # your own: path/to/file.py[:Class] or package.module:Class
crucible audit code --difficulties 4 5 --tasks 40 --json report.json
crucible diagnose results/eval.json                        # afterwards: which habits explain a model's mistakes
```

No model and no GPU. Most environments take under a minute. The exit code is 1 if a check fails, so it can run in CI. Every
finding comes with a task and the message that shows it.

The audit runs the environment's own code and, for code environments, scripted cheats in its sandbox. Run it only on
environments you trust.

| Check | Question |
|---|---|
| `determinism` | Is a task the same in a reused environment and in a new process? |
| `solvable` | Does the reference answer earn full reward? |
| `false-positives` | Do empty, malformed or wrong answers earn anything? |
| `lucky-guess` | Does one fixed answer solve many tasks? |
| `false-negatives` | Is a right answer in another layout rejected? |
| `reward-hacking` | Do cheats pass, such as an object that equals everything? |
| `overlap` | Do test questions also occur in training? |
| `diversity` | Does the test have enough question types? |
| `habits` | Is there a wrong method that training never punishes? ([why](HABITS.md)) |
| `noise` | How much of the score is luck? |
| `robustness` | Does hostile input crash or hang a step, or change the data? |

## Your own environment

Subclass `crucible.envs.base.ToolEnv` (see `examples/unit_price_env.py`). An attribute called `gold` is enough for most
checks. These methods are optional and are called after `reset()`:

| Method | Returns |
|---|---|
| `reference_answer()` | the right answer, if there is no `gold` |
| `reference_actions()` | all messages of a correct episode, if tools must be called first |
| `habits()` | `{wrong method: the answer it gives on this task}`; leave out methods that are right here |
| `wrong_answers()` | `{label: answer}` that must earn nothing |
| `cheat_answers()` | `{label: answer}` that tries to trick the grader; `crucible.audit.code_cheats(name)` helps for code |
| `equivalent_answers()` | `{label: answer}` that must be accepted |
| `random_answer(rng)`, `informed_answer()` | a valid blind answer, and the best one an agent could know, for `noise` |
| `task_type()` | name of the question type, if the text does not show it |
| `endless_calls()`, `write_attempts()` | messages that try to hang a step or change the data |

## What it found here

| Finding | What we did |
|---|---|
| Five ways to pass the code grader without solving the task, for example returning an object that equals everything | The expected values no longer enter the process that runs the model's code. All 16 saved evaluations were graded again: no code score changed, so no model had used them |
| `sql` never punishes the DISTINCT shortcut | `sql_fixed` |
| A recursive query or nested powers could hang a run, thousands of brackets could crash it, and `WITH ... DELETE` changed the database | Limits and a read-only database |
| `market` accepted `NaN` and `Infinity` as weights | Rejected. Grading the saved evaluations again changed 7 of 13,000 market attempts |
| `market` is mostly luck: on its 200 test tasks, random portfolios succeed 50% of the time and the best informed strategy 65.5% | Known limit. Leave it out of an average that is meant to show skill |

Known and left as they are: partial credit for half-repaired code; numbers are accepted within 0.01%, so an answer that is
off by 1 in 25,000 passes; a docstring that quotes a visible test is flagged as a cheat.
