# Habits: what a correct grader can still teach

Short version: our SQL grader marks every answer correctly. Even so, two of our four reinforcement learning runs at 2B
came out much worse on one question type than the model they started from. The training tasks never contained a case
where the shortcut those models use gives a wrong answer. `crucible audit` now looks for that before training, and
`sql_fixed` is the repaired training set. In a test with three seeds per arm, no run trained on it used the shortcut
(see "Result"). A second test on Spider is weaker (see "Result of the Spider experiment").

## What happened

Held-out question type (71 of the 200 SQL test tasks): *How many different orders contain at least one 'toys' product?*
The right query needs `COUNT(DISTINCT order_id)`, because an order can contain two toys.

| Model | Correct, one try | Wrong answers equal to the count without `DISTINCT` | Attempts with that mistake, 8 tries per task |
|---|---|---|---|
| 2B SFT (start of all RL runs but one) | 71 of 71 | - | 59 of 568 |
| 2B SFT + GRPO, seed 0, step 38 | 71 of 71 | - | 14 of 568 |
| 2B SFT + GRPO, seed 1 | 26 of 71 | 45 of 45 | 290 of 568 |
| 2B SFT + Dr. GRPO | 28 of 71 | 43 of 43 | 243 of 568 |
| 2B GRPO without SFT | 70 of 71 | 0 of 1 | 34 of 568 |

Training asks for `DISTINCT` only in questions that contain the word "distinct". A policy that has learned "write
DISTINCT when the question says so" therefore solves every training task. Out of 600 sampled training tasks, the number
that punish this habit is zero. On the test it costs 33 points at difficulty 2.

Because the reward cannot tell the two policies apart, it depends on chance which one a run ends up with. That fits the
large difference between seeds (100% and 77.5% on the same SQL test), but it is an explanation, not a proof.

The 9B model makes another mistake: it searches for 'garden' in the product *name*, gets 0 and answers 0 (17 of 17 wrong
answers, before and after GRPO). Training does punish that habit, on 28.5% of the tasks, so the audit does **not** explain
this one.

## The method

1. **Write down wrong methods.** An environment can define `habits()`: for the current task, the answer that each wrong
   method would give. For SQL these are edits of the reference query (`habit_queries` in `crucible/envs/sql_env.py`).
2. **Run them over the training tasks, without a model.** `crucible audit sql` reports every habit that (almost) no
   training task punishes, and what it costs on the test.
3. **Repair the tasks.** `sql_fixed` adds question types that need `DISTINCT` without saying so and redraws each task until
   every habit that applies to it gives a wrong answer. The test split is the same as before.
4. **Name the mistakes of a trained model.** `crucible diagnose results/x.json` compares each wrong answer with the answer
   of each habit on the same task.

| Habit | Punished by `sql` | Punished by `sql_fixed` | Cost on the test |
|---|---|---|---|
| uses DISTINCT only when the question says 'distinct' | **0%** | 43.0% | 33 points |
| never uses DISTINCT | 10.0% | 47.2% | 33 points |
| counts rows instead of adding up amounts | 14.0% | 10.8% | 63 points |
| forgets the filter on order status | 23.5% | 14.8% | 24 points |
| searches for a category in the product name | 28.5% | 25.2% | 35 points |

## The experiment

Written down before running it. Script: `hpc/habits_experiment.sh`, about 7 GPU hours of training plus evaluations.

- Two arms that differ in one word of the config: `sql` (`grpo_qwen35_2b.yaml`) and `sql_fixed`
  (`grpo_qwen35_2b_fixed.yaml`). Same SFT adapter, same 38 steps, seeds 0, 1 and 2 in each arm. All six runs are new: the
  runs above used an older task sampler.
- **Main measure:** share of attempts with the missing-`DISTINCT` mistake on the "different orders" questions, 8 tries per
  task, from `crucible diagnose`.
- **Prediction:** below 5% for every seed of the repaired arm; at least one seed above 20% in the original arm.
- **Would count against the idea:** a repaired seed above 20%, or no original seed above 20% (then the difference between
  the old runs was something else).
- Also reported: SQL success, and code and math success, which should not change.

Three seeds per arm can show a large effect and nothing finer.

## Result (15 December 2026)

Six runs on two A100s at NYU, about four hours. Test: 200 held-out tasks per environment, 8 sampled tries each
(1,600 attempts), plus one greedy try. The habit is counted on the 520 SQL attempts where it gives a wrong answer.

| Run | Habit (of 520) | SQL | Code | Math | Market |
|---|---|---|---|---|---|
| original, seed 0 | 8 (1.5%) | 99.2 | 82.2 | 99.6 | 58.4 |
| original, seed 1 | **118 (22.7%)** | 92.1 | 76.8 | 99.7 | 58.1 |
| original, seed 2 | 44 (8.5%) | 95.7 | 66.1 | 98.6 | 58.5 |
| repaired, seed 0 | 0 | 99.7 | 75.4 | 99.9 | 56.4 |
| repaired, seed 1 | 0 | 99.8 | 72.9 | 99.3 | 58.4 |
| repaired, seed 2 | 0 | 99.8 | 73.4 | 99.6 | 57.8 |
| **mean, original** | **170 of 1,560** | 95.7 | 75.0 | 99.3 | 58.3 |
| **mean, repaired** | **0 of 1,560** | 99.8 | 73.9 | 99.6 | 57.5 |

Success in % over the 8 sampled tries.

- **The prediction held.** Every repaired seed is below 5% (all three at 0). One original seed is above 20% (22.7%).
- **Stronger than predicted:** all three original seeds use the habit to some degree. In seed 1 it is 118 of its 126
  SQL mistakes. No repaired run used it once.
- **SQL:** 95.7% to 99.8% on average. Every SQL mistake the repaired runs made was a missing answer or unexplained,
  not a known habit.
- **Code, math and market did not clearly change.** Code differs by 1.1 points on average, while the original seeds
  alone range from 66 to 82. After seeds 0 and 1, code looked 4 to 7 points worse with repaired tasks. Seed 2 did not
  confirm it.
- **The habit shows in sampled answers.** With greedy decoding all six runs answer 99.5–100% of the SQL tasks
  correctly. Training samples, so sampled answers are what reinforcement learning shapes.

What this does not show: that the same holds for other habits, other environments or larger models; three seeds per arm
cannot measure an effect much smaller than this one. Raw results are on NYU scratch under `crucible_habits/results`.

## Second experiment: Spider

Written down on 15 December 2026, before running it. Same script with `DATA=spider`; the data comes from
`hpc/spider_prep.sh` (see [PUBLIC_SQL.md](PUBLIC_SQL.md)).

- Two arms: `spider` (Spider train questions on the databases as shipped) and `spider_fixed` (the same 2,388 questions;
  395 of them on a patched database). Same SFT adapter as above, which never saw Spider; 38 steps; seeds 0, 1 and 2.
- Both arms are tested on 200 repaired Spider test questions (`spider_fixed`, test split) and on 200 BIRD dev questions,
  8 tries per question.
- **Main measure:** share of attempts on the Spider test questions whose answer is the value one of the 11 wrong methods
  gives on that database, from `crucible diagnose`.
- **Prediction:** all three seeds of the original arm have a higher share than all three seeds of the repaired arm. If the
  arms did not differ, this order would come up 1 time in 20.
- **Would count against the idea:** any repaired seed at or above any original seed.
- Also reported: Spider and BIRD success. BIRD success should not differ between arms by more than the seed spread.

This prediction is less safe than the first one. Only 17% of the training questions are patched, against all of the
"different orders" questions in `sql_fixed`, so the effect may be too small for three seeds to show.

## Result of the Spider experiment (15 December 2026)

Six runs on two A100s at NYU, about 3.5 hours. On the cluster 394 training questions were patched, not 395: its SQLite
(3.54.1) gives one answer differently from the one the audit was first run with (3.40.1). The wrong-method counts were
computed afterwards on a separate machine from the saved answers. There one of the 200 test questions is a different
question, so `diagnose` skips its attempts (it compares each attempt's recorded right answer with its own). None of
those attempts matched a wrong method, and for seed 0 the counts equal the cluster's exactly.

Spider test: 200 repaired questions, 8 tries each (1,600 attempts).

| Run | Answer equals a wrong method's | Failed attempts | Spider success | BIRD success |
|---|---|---|---|---|
| original, seed 0 | 81 (5.1%) | 502 | 68.6 | 32.0 |
| original, seed 1 | 82 (5.1%) | 447 | 72.1 | 35.8 |
| original, seed 2 | 79 (4.9%) | 542 | 66.1 | 31.8 |
| repaired, seed 0 | 71 (4.4%) | 446 | 72.1 | 34.6 |
| repaired, seed 1 | 48 (3.0%) | 362 | 77.4 | 39.1 |
| repaired, seed 2 | 73 (4.6%) | 414 | 74.1 | 31.7 |
| **mean, original** | **242 of 4,800** | | 68.9 | 33.2 |
| **mean, repaired** | **192 of 4,800** | | 74.5 | 35.1 |

Success in % over the 8 sampled tries. With one greedy try, Spider success is 66.0, 73.5 and 64.5 (original) against
73.5, 78.5 and 74.5 (repaired).

- **The prediction held, narrowly.** All three original seeds (79–82) are above all three repaired seeds (48–73). The
  smallest gap is 6 attempts out of 1,600.
- **It may only reflect fewer mistakes overall.** As a share of *failed* attempts, the arms overlap: 14.6–18.3% original,
  13.3–17.6% repaired. The repaired runs make fewer mistakes of every kind, not clearly fewer of the eleven listed.
- **Spider success went up 5.6 points** on average, and every repaired seed scores at least as well as every
  original seed (seed 0 repaired and seed 1 original tie at 72.1). The test is graded on repaired databases, so part of this is the
  test punishing what the original training paid.
- **BIRD did not clearly change:** 35.1% against 33.2%, smaller than the spread between seeds (31.7–39.1). As predicted.
- No single wrong method stands out. The most common are counting rows instead of adding up, forgetting a condition,
  JOIN for LEFT JOIN, and sorting the wrong way; each is at most 24 attempts in a run.
- BIRD wrong-method counts are not reported for all seeds. The second machine built its BIRD questions in an earlier
  audit run, and almost none of them are the questions the cluster tested; `diagnose` now notices this and skips them.

Compared with the first experiment, this one is much weaker. There, one habit went from 170 attempts to 0. Here, the
measure moved by about a fifth, and it moved with success. Patching 17% of the training questions reduces wrong
answers in general. Three seeds cannot show that it removes particular habits.

## Limits

- The list of habits was written **after** reading the mistakes of earlier runs. The experiment above tested one written
  prediction about one habit. The Spider experiment is the second written prediction. It held, but by a margin that
  fewer mistakes overall would also explain.
- A habit has to be written by a person. A wrong method nobody thought of is not found.
- One environment, two model sizes of one model family.
- A match in `diagnose` means the same number, not proof of the same reasoning.

## Related work

We looked at the closest papers we could find in December 2026. The list is not a full survey.

- [Before the Model Learns the Bug: Fuzzing RLVR Verifiers](https://arxiv.org/abs/2606.01066) tests *graders* with
  adversarial answers before training. It looks for graders that accept wrong answers and does not train a language model.
- [Auditing Reward Hackability in Code RL Training Environments](https://arxiv.org/abs/2606.16062) finds test suites that
  accept wrong patches. It names training on repaired against broken tasks as future work.
- [LLMs Gaming Verifiers](https://arxiv.org/abs/2604.15149) trains a 7B model against a grader that accepts shortcuts and
  repairs the grader.
- [Shortcuts and Boundaries](https://arxiv.org/abs/2611.12865) is closest in spirit: the grader is sound and the reward
  leaves out a requirement. It changes the reward, and we found no check of the training tasks before training.
- [Wrong the Same Way](https://arxiv.org/abs/2611.13218) compares patched and original graders over several seeds, with a
  very small transformer.
- [Semantic Evaluation for Text-to-SQL with Distilled Test Suites](https://aclanthology.org/2020.emnlp-main.29) (EMNLP
  2020) is the root of the idea for evaluation: wrong SQL can give the right result on one database, so choose databases
  that tell them apart.
- [Single-Database Rewards Are Hackable](https://arxiv.org/abs/2611.34363) (preprint) is the closest for SQL. It shows
  that rewards from one database pay wrong queries, measures this per kind of wrong query on a synthetic schema, and
  trains with a reward that grades on hidden edited databases. It changes the reward, not the tasks, and does not look at
  the wording of questions or at public training data.
- [Human-Level Text-to-SQL via RL on Verified Data](https://arxiv.org/abs/2603.20004) (preprint) repairs wrong reference
  answers in 2.5k BIRD train questions and trains on the repaired set. A wrong reference is a broken grader; our habits
  appear with a correct one.

What we did not find in any of them: run known wrong *methods* over the *training tasks* of a correct grader, report the
ones that are never punished, including those tied to the wording of a question, add tasks that punish them, and train on
both versions. [PUBLIC_SQL.md](PUBLIC_SQL.md) applies the same audit to Spider and BIRD.
