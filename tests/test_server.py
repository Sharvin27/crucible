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
