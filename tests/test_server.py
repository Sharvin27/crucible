import json
import os

import pytest

os.environ["CRUCIBLE_DB_URL"] = "sqlite:///:memory:"

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from crucible.envs.remote import RemoteEnv  # noqa: E402
from crucible.server import app as app_module  # noqa: E402


@pytest.fixture
def client():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from crucible.server.db import Base

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    app_module.SessionLocal = sessionmaker(engine, expire_on_commit=False)
    return TestClient(app_module.app)


def test_env_session_roundtrip(client):
    envs = client.get("/api/envs").json()
    assert {e["name"] for e in envs} >= {"sql", "code"}
    r = client.post("/api/envs/sql/sessions", json={"seed": 1, "difficulty": 1}).json()
    sid = r["session_id"]
    step = client.post(f"/api/sessions/{sid}/step",
                       json={"action": '<tool>{"name": "list_tables", "arguments": {}}</tool>'}).json()
    assert "customers" in step["observation"] and not step["done"]
    done = client.post(f"/api/sessions/{sid}/step", json={"action": "<answer>nope</answer>"}).json()
    assert done["done"]
    assert client.post(f"/api/sessions/{sid}/step", json={"action": "x"}).status_code == 409
    assert client.delete(f"/api/sessions/{sid}").json()["ok"]
    assert client.post(f"/api/sessions/{sid}/step", json={"action": "x"}).status_code == 404


def test_remote_env_client(client):
    env = RemoteEnv("math", client=client)
    task = env.reset(seed=2)
    assert "calculator" in env.system_prompt() and task
    res = env.step('<tool>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool>')
    assert res.observation == "42"
    env.close()


def test_runs_metrics_trajectories(client):
    run = client.post("/api/runs", json={"name": "t", "kind": "grpo", "config": {"lr": 1e-5}}).json()
    rid = run["id"]
    for s in range(3):
        client.post(f"/api/runs/{rid}/metrics", json={"step": s, "values": {"rollout/reward": s / 2}})
    series = client.get(f"/api/runs/{rid}/metrics").json()
    assert series["rollout/reward"] == [[0, 0.0], [1, 0.5], [2, 1.0]]
    client.post(f"/api/runs/{rid}/trajectories",
                json={"step": 2, "items": [{"task": {"env": "sql"}, "reward": 1.0, "messages": []}]})
    assert client.get(f"/api/runs/{rid}/trajectories").json()[0]["env"] == "sql"
    assert client.patch(f"/api/runs/{rid}", json={"status": "finished"}).json()["status"] == "finished"


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_API_KEY", "secret")
    assert client.post("/api/runs", json={"name": "x"}).status_code == 401
    assert client.post("/api/runs", json={"name": "x"}, headers={"x-api-key": "secret"}).status_code == 200


def test_job_kind_whitelist(client):
    assert client.post("/api/jobs", json={"kind": "rm -rf", "args": []}).status_code == 400


# ---- evaluation results --------------------------------------------------------------------------------------------
TOOL = '<tool>{"name": "list_tables", "arguments": {}}</tool>'


def attempt(env, seed, success, question="How many orders?", info=None, replies=None):
    """One trajectory in the layout ``crucible eval`` writes."""
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": question}]
    for said, observed in replies or [("<answer>7</answer>", None)]:
        messages.append({"role": "assistant", "content": said})
        if observed is not None:
            messages.append({"role": "user", "content": "Observation:\n" + observed})
    turns = sum(m["role"] == "assistant" for m in messages)
    return {"task": {"env": env, "seed": seed, "difficulty": 2, "split": "test", "group_id": seed}, "messages": messages,
            "reward": float(success), "success": success, "num_turns": turns, "info": info or {}, "hack_flags": [],
            "num_policy_tokens": 10}


def write_eval(folder, name, attempts):
    rate = sum(t["success"] for t in attempts) / len(attempts)
    env = attempts[0]["task"]["env"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({
        "summary": {f"{env}/success": rate, "mean/success": rate}, "n_tasks": len(attempts), "difficulty": 2, "k": 1,
        "trajectories": attempts}))


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    folder = tmp_path / "results"
    folder.mkdir()
    monkeypatch.setenv("CRUCIBLE_RESULTS_DIR", str(folder))
    return folder


def test_results_list_labels_missing_models_and_bad_files(client, results_dir):
    write_eval(results_dir, "qwen35_2b_sft_greedy", [attempt("sql", i, i < 3) for i in range(4)])
    write_eval(results_dir, "qwen35_2b_base_greedy", [attempt("sql", i, False) for i in range(4)])
    write_eval(results_dir, "qwen35_9b_grpo_seed2_greedy", [attempt("sql", i, True) for i in range(4)])
    write_eval(results_dir / "old_overlapping_test", "qwen35_2b_grpo38_greedy", [attempt("sql", 0, True)])
    (results_dir / "half_copied.json").write_text('{"summary": {')
    (results_dir / "notes.json").write_text('{"hello": 1}')
    body = client.get("/api/results").json()
    ready = [m for m in body["models"] if m["status"] == "ready"]
    assert [(m["family"], m["label"], m["detail"]) for m in ready] == [
        ("Qwen3.5-2B", "Base model", ""), ("Qwen3.5-2B", "SFT", ""), ("Qwen3.5-9B", "SFT + GRPO", "seed 2")]
    assert ready[1]["envs"]["sql"]["success"] == 0.75 and ready[1]["envs"]["sql"]["tasks"] == 4
    assert ready[1]["envs"]["sql"]["endings"] == {"solved": 3, "wrong": 1, "turns": 0, "context": 0}
    missing = {m["id"]: m for m in body["models"] if m["status"] == "missing"}
    assert "qwen35_2b_grpo38" in missing and "qwen35_2b_base" not in missing  # the sub-folder is not read
    assert "envs" not in missing["qwen35_2b_grpo38"] and missing["qwen35_2b_grpo38"]["label"] == "SFT + GRPO"
    assert {p["file"] for p in body["problems"]} == {"half_copied.json", "notes.json"}


def test_results_read_what_the_harness_writes(client, results_dir, tok):
    from crucible.eval.harness import evaluate_engine, wilson_ci
    from crucible.rl.rollout import RolloutEngine
    from crucible.server.results import wilson_ci as server_wilson_ci
    from tests.conftest import ScriptedGenerator

    script = ['<tool>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool>', "no tag", "<answer>36</answer>"]
    engine = RolloutEngine(ScriptedGenerator(tok, script), tok, max_new_tokens=200, max_seq_len=100_000)
    summary = evaluate_engine(engine, ["math"], n_tasks=6, out_path=str(results_dir / "qwen35_2b_sft_greedy.json"))["summary"]
    model = next(m for m in client.get("/api/results").json()["models"] if m["status"] == "ready")
    row = model["envs"]["math"]
    assert [row["success"], row["lo"], row["hi"]] == [summary[f"math/success{s}"] for s in ("", "_lo", "_hi")]
    assert (row["tool_calls"], row["turns"], row["clean_format"]) == (1.0, 3.0, 0.0) and not model["warnings"]
    for p, n in [(0.0, 200), (0.465, 200), (1.0, 64)]:
        assert server_wilson_ci(p, n) == wilson_ci(p, n)


def test_results_average_shown_next_to_seeds_not_instead(client, results_dir):
    for name, solved in [("qwen35_2b_grpo38", 2), ("qwen35_2b_grpo_seed1", 4), ("qwen35_2b_grpo_drgrpo", 1)]:
        write_eval(results_dir, name, [attempt("sql", i, i < solved) for i in range(4)])
    body = client.get("/api/results").json()
    assert [m["overall"]["success"] for m in body["models"] if m["status"] == "ready"] == [0.5, 1.0, 0.25]
    (avg,) = body["averages"]  # Dr. GRPO is another recipe, so it is not averaged in
    assert avg["members"] == ["qwen35_2b_grpo38", "qwen35_2b_grpo_seed1"] and avg["overall"]["success"] == 0.75
    write_eval(results_dir, "qwen35_2b_grpo50", [attempt("sql", i, True) for i in range(4)])
    assert client.get("/api/results").json()["averages"] == []  # two checkpoints of seed 0: unclear which one counts


def test_result_ids_cannot_leave_the_folder(client, results_dir):
    write_eval(results_dir, "ok", [attempt("sql", 0, True)])
    write_eval(results_dir.parent, "secret", [attempt("sql", 0, True)])
    write_eval(results_dir / "old_overlapping_test", "old", [attempt("sql", 0, True)])
    assert client.get("/api/results/pairs", params={"a": "ok", "b": "ok"}).status_code == 200
    for bad in ["../secret", "..\\secret", "old_overlapping_test/old", str(results_dir.parent / "secret"), "ok.json", ""]:
        assert client.get("/api/results/pairs", params={"a": "ok", "b": bad}).status_code == 404
        assert client.get("/api/results/pairs/sql/2/0", params={"a": bad, "b": "ok"}).status_code == 404


def test_pairs_only_join_the_same_task(client, results_dir):
    view = '<tool>{"name": "view_code", "arguments": {}}</tool>'
    write_eval(results_dir, "a", [attempt("sql", 0, False), attempt("sql", 1, False), attempt("sql", 2, False, "Old?"),
                                  attempt("sql", 3, False, info={"gold": 5.0}),
                                  attempt("code", 4, False, replies=[(view, "def f(): pass"), ("<answer>x</answer>", None)])])
    write_eval(results_dir, "b", [attempt("sql", 1, True), attempt("sql", 2, True, "New?"),
                                  attempt("sql", 3, True, info={"gold": 6.0}), attempt("sql", 9, True),
                                  attempt("code", 4, True, replies=[(view, "def g(): pass"), ("<answer>x</answer>", None)])])
    body = client.get("/api/results/pairs", params={"a": "a", "b": "b"}).json()
    assert [(t["env"], t["seed"], t["a"]["success"], t["b"]["success"]) for t in body["tasks"]] == [("sql", 1, False, True)]
    # seed 2: other question; seed 3: other correct answer; code 4: same question, but another bug in the code
    assert body["unmatched"] == {"only_a": 1, "only_b": 1, "different_task": 3}
    assert client.get("/api/results/pairs/sql/2/2", params={"a": "a", "b": "b"}).status_code == 404
    assert client.get("/api/results").json()["models"][-1]["different_tasks"] == ["code", "sql"]


def test_pair_shows_both_attempts(client, results_dir):
    write_eval(results_dir, "a", [attempt("sql", 1, False, replies=[(f"Let me look. {TOOL}", "Error: boom"), ("hm", None)],
                                          info={"truncated": True, "invalid_turns": 1})])
    write_eval(results_dir, "b", [attempt("sql", 1, True, replies=[(TOOL, "orders"), ("<answer>7</answer>", None)],
                                          info={"gold": 7.0, "x": float("nan")})])
    body = client.get("/api/results/pairs/sql/2/1", params={"a": "a", "b": "b"}).json()
    assert body["expected"] == 7.0 and body["split"] == "test"
    first, second = body["a"]["steps"]
    assert (first["thought"], first["tool"], first["observation"], first["error"]) == ("Let me look.", "list_tables", "Error: boom", True)
    assert second["kind"] == "invalid" and second["observation"] is None and body["a"]["ending"] == "turns"
    assert body["b"]["steps"][1]["answer"] == "7" and body["b"]["ending"] == "solved"


# ---- run folders ---------------------------------------------------------------------------------------------------
def test_import_run_folder(client, tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_RUNS_DIR", str(tmp_path))
    folder = tmp_path / "grpo-x"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model": "/scratch/someone/models/qwen", "steps": 300}))
    first = [{"step": s, "time": 1.0, "train/kept_frac": 1.0, "rollout/success": 0.1} for s in range(1, 5)]
    second = [{"step": s, "time": 2.0, "train/kept_frac": 0.5, "rollout/success": float("nan")} for s in range(3, 4)]
    lines = [json.dumps(r) for r in first + second] + ['{"step": 4, "cut o']
    (folder / "metrics.jsonl").write_text("\n".join(lines))
    (folder / "trajectories.jsonl").write_text(json.dumps({"step": 3, **attempt("sql", 1, True)}) + "\n")
    client.post("/api/runs", json={"name": "grpo-live", "kind": "grpo"})
    (tmp_path / "grpo-live").mkdir()
    (tmp_path / "grpo-live" / "metrics.jsonl").write_text(lines[0])
    (tmp_path / "no-metrics").mkdir()

    states = {r["name"]: r["state"] for r in client.get("/api/local-runs").json()}
    assert states == {"grpo-x": "new", "grpo-live": "live"}
    (run,) = client.post("/api/local-runs/import", json={"names": ["grpo-x", "grpo-live"]}).json()
    assert (run["kind"], run["status"], run["config"]["model"]) == ("grpo", "imported", "models/qwen")
    series = client.get(f"/api/runs/{run['id']}/metrics").json()
    assert series["train/kept_frac"] == [[1, 1.0], [2, 1.0], [3, 0.5]]  # the resumed attempt replaces steps 3 and 4
    assert series["rollout/success"] == [[1, 0.1], [2, 0.1]] and "time" not in series
    assert client.get(f"/api/runs/{run['id']}/trajectories").json()[0]["env"] == "sql"

    with open(folder / "metrics.jsonl", "a") as f:
        f.write("\n" + json.dumps({"step": 5, "train/kept_frac": 0.25}))
    assert {r["name"]: r["state"] for r in client.get("/api/local-runs").json()}["grpo-x"] == "changed"
    (again,) = client.post("/api/local-runs/import", json={"names": ["grpo-x"]}).json()
    assert again["id"] == run["id"] and len(client.get("/api/runs").json()) == 2
    assert client.get("/api/runs").json()[0]["last_step"] == 5

    assert client.post("/api/local-runs/import", json={"names": ["../grpo-x"]}).status_code == 404
    monkeypatch.setenv("CRUCIBLE_API_KEY", "secret")
    assert client.post("/api/local-runs/import", json={"names": ["grpo-x"]}).status_code == 401


def test_habits_page_data(client, results_dir):
    from crucible.envs import make

    env, rows = make("sql"), []
    for seed in range(12):
        question = env.reset(seed=seed, split="test", difficulty=2)
        wrong = env.conn.execute(env.gold_sql.replace("DISTINCT ", "")).fetchone()[0]
        row = attempt("sql", seed, wrong == env.gold)
        row["messages"] = [{"role": "system", "content": "s"}, {"role": "user", "content": question},
                           {"role": "assistant", "content": f"<answer>{wrong}</answer>"}]
        rows.append(row)
    write_eval(results_dir, "qwen35_2b_sft_greedy", rows)
    body = client.get("/api/habits").json()
    old, fixed = (t["habits"]["uses DISTINCT only when the question says 'distinct'"] for t in body["training"])
    assert old["punished_in_training"] == 0 < fixed["punished_in_training"]
    (model,) = body["models"]
    assert model["failed"] == sum(model["habits"].values()) > 0 and model["unexplained"] == 0
