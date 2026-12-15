# Wrong methods that public text-to-SQL data rewards

Spider and BIRD grade a query by running it on **one** database and comparing the rows. A wrong query that happens to
return the same rows on that database is graded as right. For evaluation that is a known problem (Zhong et al., 2020).
For reinforcement learning it is worse: the model is *paid* for the wrong method, every time the question comes up.

`crucible audit-sql` measures how often this happens, method by method, and repairs the questions where it does.

## What it does

For every question it writes the reference query wrong in eleven common ways, using `sqlglot`:

| Wrong method | Example change |
| --- | --- |
| uses DISTINCT only when the question says so | every `DISTINCT` removed, unless the question says distinct, different or unique |
| never uses DISTINCT | every `DISTINCT` removed |
| adds DISTINCT everywhere | `SELECT` becomes `SELECT DISTINCT` (without grouping or aggregates), `COUNT(x)` becomes `COUNT(DISTINCT x)` |
| forgets a condition | one part of a `WHERE ... AND ...` dropped |
| forgets HAVING | the `HAVING` clause dropped |
| gets a boundary wrong (> for >=) | `>` and `>=` swapped, `<` and `<=` swapped |
| counts rows instead of adding up | `SUM(x)` becomes `COUNT(*)` |
| counts missing values | `COUNT(x)` becomes `COUNT(*)`, so rows where `x` is empty count too |
| mixes up JOIN and LEFT JOIN | one `JOIN ... ON` swapped for a `LEFT JOIN`, or back |
| keeps duplicates in UNION | `UNION` becomes `UNION ALL` |
| sorts in the wrong direction | `ASC` and `DESC` swapped |

Each wrong query that differs from the reference gets one of these labels:

- **punished**: it already gives a different result on the shipped database.
- **hole**: it gives the same result on the shipped database, and small random edits (insert a row, change some values)
  that keep every declared primary and foreign key valid make the two queries disagree. The edits are stored as the
  question's **patch**.
- **unproven**: no edit was found. Often the two queries are equivalent on every valid database (a `LEFT JOIN` on a
  foreign key that may not be empty, a `DISTINCT` on a primary key). Sometimes the search was too short.

Then it checks whether BIRD's official comparison, `set(predicted) == set(gold)`, would pay the wrong query on the shipped
database. Sets drop duplicate rows, so this comparison cannot see most missing or extra `DISTINCT`s in a select list.

Each repaired question carries its patch: a few SQL statements that turn the shipped database into one where every hole
of that question is punished, while the reference query still runs. The patches are found with a fixed amount of SQLite
work per question, not a time limit, so a second run gives the same file.

### Checks

- Every patch was replayed on a fresh copy of the shipped database: the reference query gives the stored value, no wrong
  method labelled punished or hole is paid, and no row violates a declared foreign key that was valid before
  (`PRAGMA foreign_key_check`, over the edited tables and every table that points to them).
- Seven holes, one per method, were checked by hand on Spider dev. All were real.
- `tests/test_public_sql.py` runs the whole pipeline on a small database with the same layout.

## Results

Run in December 2026 with `--tries 100`. Spider train is `train_spider.json` plus `train_others.json`.

| | Spider train | Spider dev | Spider test | BIRD dev |
|---|---|---|---|---|
| questions | 8,659 | 1,034 | 2,147 | 1,534 |
| skipped (reference fails or is too slow) | 11 | 6 | 2 | 20 |
| reference result is empty | 1,659 | 53 | 62 | 1 |
| **pay at least one wrong method that a valid database punishes** | **2,741 (32%)** | **349 (34%)** | **833 (39%)** | **544 (36%)** |
| of these, every listed wrong method fails after the patch | 1,771 | 262 | 530 | 71 |
| DISTINCT changes the answer | 614 | 82 | 227 | 215 |
| of these, the question says distinct, different or unique | 384 (63%) | 48 (59%) | 136 (60%) | 4 (2%) |

Hole rate: of the wrong queries that some valid database tells apart from the reference, the share that the shipped
database pays. In brackets: holes / (holes + punished).

| Wrong method | Spider train | Spider dev | Spider test | BIRD dev |
|---|---|---|---|---|
| uses DISTINCT only when the question says so | 28% (64/230) | 6% (2/34) | 21% (19/91) | 8% (16/211) |
| never uses DISTINCT | 27% (164/614) | 7% (6/82) | 24% (54/227) | 7% (16/215) |
| adds DISTINCT everywhere | 83% (1832/2198) | 85% (230/272) | 85% (497/585) | 56% (336/601) |
| forgets a condition | 11% (442/4075) | 7% (39/542) | 12% (130/1108) | 10% (174/1817) |
| forgets HAVING | 8% (31/400) | 9% (7/77) | 5% (8/156) | 0% (0/16) |
| gets a boundary wrong (> for >=) | 47% (479/1016) | 38% (52/136) | 44% (147/332) | 42% (95/228) |
| counts rows instead of adding up | 9% (23/270) | 0% (0/33) | 8% (6/80) | 5% (8/171) |
| counts missing values | 100% (1/1) | – | – | 27% (12/45) |
| mixes up JOIN and LEFT JOIN | 39% (265/683) | 46% (61/133) | 40% (110/274) | 43% (70/164) |
| keeps duplicates in UNION | 52% (30/58) | 100% (5/5) | 44% (8/18) | – |
| sorts in the wrong direction | 2% (30/1586) | 2% (4/225) | 2% (11/500) | 2% (6/291) |

Share of all wrong queries that BIRD's set comparison pays on the shipped database:

| Wrong method | Spider train | Spider dev | Spider test | BIRD dev |
|---|---|---|---|---|
| uses DISTINCT only when the question says so | 95% of 1,021 | 79% of 38 | 80% of 122 | 76% of 233 |
| never uses DISTINCT | 88% of 1,445 | 60% of 87 | 77% of 269 | 76% of 237 |
| adds DISTINCT everywhere | 99% of 4,076 | 98% of 393 | 98% of 856 | 86% of 1,112 |
| forgets a condition | 51% of 7,216 | 20% of 609 | 20% of 1,179 | 21% of 2,030 |
| forgets HAVING | 20% of 462 | 14% of 81 | 10% of 164 | 24% of 21 |
| gets a boundary wrong (> for >=) | 66% of 1,525 | 52% of 174 | 57% of 421 | 59% of 316 |
| counts rows instead of adding up | 15% of 289 | 0% of 33 | 10% of 80 | 10% of 181 |
| counts missing values | 100% of 231 | 100% of 4 | 100% of 10 | 92% of 390 |
| mixes up JOIN and LEFT JOIN | 93% of 6,130 | 86% of 514 | 87% of 1,254 | 94% of 1,409 |
| keeps duplicates in UNION | 100% of 67 | 100% of 11 | 100% of 22 | 100% of 1 |
| sorts in the wrong direction | 44% of 1,821 | 26% of 235 | 38% of 512 | 14% of 311 |

What stands out:

- **About a third of all questions pay at least one wrong method**: 32% of Spider train, 39% of Spider test, 36% of BIRD
  dev. On these questions reinforcement learning pays the wrong method as much as the right one.
- **Boundaries and joins are the biggest holes.** `>` for `>=` is paid in 38–47% of the cases where it matters,
  `JOIN` for `LEFT JOIN` in 39–46%.
- **Adding DISTINCT everywhere is mostly not punished**: 83–85% in Spider, 56% in BIRD. Always writing it costs little.
- **The wording cue differs between datasets.** In Spider about 60% of the questions where `DISTINCT` changes the answer
  say distinct, different or unique; in BIRD dev 4 of 215 do. On the shipped BIRD databases, the habit "use DISTINCT
  only when the question says so" already gives a wrong answer on 195 of the 211 questions where it applies.
- **Empty answers**: 1,395 of the 1,659 `train_others` questions (older datasets with nearly empty databases) and 264 of
  the 6,989 main Spider train questions have an empty right answer. Any query that finds nothing gets full reward there.
- **BIRD's set comparison** pays 60–99% of the DISTINCT mistakes, so a reward built on it rarely punishes one.
- On BIRD few questions are repaired completely (71 of 544): most of its other wrong queries are unproven, often because
  they are equivalent on every valid database (for example `JOIN` against `LEFT JOIN` on a required foreign key).

## Use it

The data is not in this repository. Get it from the official pages, both under CC BY-SA 4.0:

- Spider: <https://yale-lily.github.io/spider> (`spider_data.zip`)
- BIRD dev: <https://bird-bench.github.io> (`dev.zip`)

```
data/
  raw/spider/spider_data/{train_spider,train_others,dev,test}.json, database/, test_database/
  raw/bird_dev/dev_20240627/dev.json, dev_databases/
```

```bash
pip install -e ".[sql]"
B=data/raw/spider/spider_data
crucible audit-sql --questions $B/train_spider.json $B/train_others.json --databases $B/database \
    --out data/spider_train.jsonl --json data/audit/spider_train.json --tries 100 --workers 6
crucible audit-sql --questions $B/test.json --databases $B/test_database --out data/spider_test.jsonl --tries 100
crucible audit-sql --questions data/raw/bird_dev/dev_20240627/dev.json \
    --databases data/raw/bird_dev/dev_20240627/dev_databases --out data/bird_dev.jsonl --tries 100 --workers 3
```

Any dataset works if it is a JSON list with `db_id`, `question` and `query` (Spider) or `SQL` (BIRD), and a folder with
`<db_id>/<db_id>.sqlite`. Each line of the output has the question, the reference query, every wrong query with its label,
the patch, and the reference value before and after the patch.

With `CRUCIBLE_SQL_DIR=data`, three environments appear:

| Environment | Questions | Database |
| --- | --- | --- |
| `spider` | Spider train (train) and Spider test (test) | shipped |
| `spider_fixed` | the same questions | patched where there is a hole |
| `bird` | BIRD dev, test split only | shipped |

The agents of this repository answer with one value, so the environments use only questions whose reference query
returns one value. Their scores cannot be compared with the Spider or BIRD leaderboards.

## Limits

- **Some reference queries are wrong.** Spider has known annotation errors ("at least 10" written as `> 10`). The audit
  takes the reference as the truth, so a hole next to a wrong reference may be the reference's fault.
- **Valid means valid for the declared schema.** The edits keep declared keys and `NOT NULL` columns, not rules nobody
  wrote down (a person has one age, a city lies in one country). A patch can therefore be legal and still unusual.
- **Unproven is not equivalent.** The search is random and bounded. A longer search would turn some of them into holes.
- **The eleven methods were chosen by us**, partly after reading the mistakes of our own models. A wrong method nobody
  listed is not found.
- **Spider and BIRD are public**, and parts of them are likely in the pretraining data of current models.
- Spider databases larger than 20 MB (three of them) are left out of the environments, not out of the audit.

## Related work

Peer-reviewed. The core trick, editing the data until a wrong program fails, is old:

- [Inferring Logical Forms From Denotations](https://aclanthology.org/P16-1003/) (ACL 2016) builds "fictitious worlds",
  edited tables on which spurious programs that got the right answer by luck fail. It ruled out most spurious programs
  on WikiTableQuestions.
- [Data Generation for Testing and Grading SQL Queries](https://arxiv.org/abs/1411.6704) (XData, VLDB Journal 2015)
  generates databases that tell a correct query from its mutants, for grading students' SQL.
- [Spider](https://aclanthology.org/D18-1425) (EMNLP 2018) and
  [BIRD](https://arxiv.org/abs/2305.03111) (NeurIPS 2023, Datasets and Benchmarks): the data.
- [Semantic Evaluation for Text-to-SQL with Distilled Test Suites](https://aclanthology.org/2020.emnlp-main.29)
  (EMNLP 2020): grade on many databases chosen to tell queries apart. Our patches use the same idea for training
  questions, one database per question, and name the wrong method each one exposes.
- [Evaluating Models' Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117)
  (Findings of EMNLP 2020): small edits that change the right answer. Here the edit is to the database, not the question.
- [SQL-R1](https://arxiv.org/abs/2504.08600) (NeurIPS 2025): reinforcement learning for text-to-SQL with an execution
  reward on one database, the setting this audit is about.

Preprints, not yet peer-reviewed:

- [Single-Database Rewards Are Hackable](https://arxiv.org/abs/2611.34363) changes the *reward*: it grades on hidden
  edited databases, on a synthetic schema, and reports per-mutation pay rates (set comparison pays every missing
  `DISTINCT`). It does not audit the public training questions or ship repaired ones.
- [Human-Level Text-to-SQL via RL on Verified Data](https://arxiv.org/abs/2603.20004) repairs wrong *annotations* in
  2.5k BIRD train questions and reports that many positive rewards in a pilot were false. It does not measure which
  wrong methods the shipped databases pay.

What this adds is narrow: a count, per wrong method, of how often the shipped databases of Spider and BIRD pay it under a
correct grader, a patch for each question where they do, and environments to train on the original and the repaired
questions side by side. Whether training on the repaired questions gives a better model is not shown yet. Two preprints
found no clear held-out gain from catching more wrong solutions in code tasks
([MBPP, preregistered](https://arxiv.org/abs/2607.11022); [SWE-Gym](https://arxiv.org/abs/2611.30207)), so the answer may
be no. Our experiment therefore measures the habit itself, not only accuracy.
