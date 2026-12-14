"""Crucible API server.

1. Environments-as-a-service: stateful env sessions over HTTP so trainers on any cluster (e.g. NYU HPC) or any
   lab's stack can roll out against our envs without importing our code  (``crucible.envs.remote.RemoteEnv``).
2. Experiment tracking: runs, metrics, trajectories (+ live WebSocket metric stream for the dashboard).
3. Evaluation results: read-only model comparison and task-by-task pairs over ``results/*.json``.
4. Job launcher: start eval / PPO / GRPO jobs as subprocesses.

Run:  uvicorn crucible.server.app:app --reload     (or: crucible serve)
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from crucible import __version__
from crucible.envs.base import Env, describe, list_envs, make
from crucible.server import local_runs, results
from crucible.server.db import Job, Metric, Run, TrajectoryRow, make_session_factory

SessionLocal = make_session_factory()
app = FastAPI(title="Crucible", version=__version__, description="RL environments-as-a-service + run tracking")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CRUCIBLE_CORS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("CRUCIBLE_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(401, "invalid or missing x-api-key")


def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


# ---------------------------------------------------------------------------------------------------------------
# Environment sessions
# ---------------------------------------------------------------------------------------------------------------
class EnvSessionManager:
    def __init__(self, max_sessions: int = 2048, ttl_s: float = 900.0):
        self.max_sessions, self.ttl_s = max_sessions, ttl_s
        self._s: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.stats = {"created": 0, "steps": 0, "expired": 0}

    def gc(self) -> None:
        now = time.time()
        with self._lock:
            dead = [k for k, v in self._s.items() if now - v["t"] > self.ttl_s]
            for k in dead:
                self._s.pop(k)["env"].close()
            self.stats["expired"] += len(dead)

    def create(self, env: Env) -> str:
        self.gc()
        with self._lock:
            if len(self._s) >= self.max_sessions:
                raise HTTPException(429, "too many active sessions")
            sid = uuid.uuid4().hex
            self._s[sid] = {"env": env, "t": time.time(), "lock": threading.Lock()}
            self.stats["created"] += 1
            return sid

    def get(self, sid: str) -> Dict[str, Any]:
        with self._lock:
            s = self._s.get(sid)
        if s is None:
            raise HTTPException(404, "unknown or expired session")
        s["t"] = time.time()
        return s

    def close(self, sid: str) -> None:
        with self._lock:
            s = self._s.pop(sid, None)
        if s:
            s["env"].close()

    def __len__(self) -> int:
        return len(self._s)


sessions = EnvSessionManager()


class ResetRequest(BaseModel):
    seed: int = 0
    split: str = Field("train", pattern="^(train|test)$")
    difficulty: int = Field(1, ge=1, le=5)
    max_turns: Optional[int] = Field(None, ge=1, le=50)


class StepRequest(BaseModel):
    action: str = Field(..., max_length=32_000)


@app.get("/healthz")
def healthz():
    return {"ok": True, "version": __version__, "active_sessions": len(sessions), **sessions.stats}


@app.get("/api/envs")
def get_envs():
    out = []
    for name in list_envs():
        env = make(name)
        out.append({"name": name, "max_turns": env.max_turns, "doc": describe(env),
                    "tools": [t.__dict__ for t in env.tools()] if hasattr(env, "tools") else []})
    return out


@app.post("/api/envs/{name}/sessions", dependencies=[Depends(require_key)])
def create_session(name: str, req: ResetRequest):
    if name not in list_envs():
        raise HTTPException(404, f"unknown env {name!r}")
    env = make(name, max_turns=req.max_turns) if req.max_turns else make(name)
    obs = env.reset(seed=req.seed, split=req.split, difficulty=req.difficulty)
    sid = sessions.create(env)
    return {"session_id": sid, "observation": obs, "system_prompt": env.system_prompt(), "max_turns": env.max_turns}


@app.post("/api/sessions/{sid}/step", dependencies=[Depends(require_key)])
def step_session(sid: str, req: StepRequest):
    s = sessions.get(sid)
    with s["lock"]:  # env objects are not thread-safe
        if s["env"].done:
            raise HTTPException(409, "episode finished")
        res = s["env"].step(req.action)
    sessions.stats["steps"] += 1
    return res.to_dict()


@app.delete("/api/sessions/{sid}", dependencies=[Depends(require_key)])
def delete_session(sid: str):
    sessions.close(sid)
    return {"ok": True}


# ---------------------------------------------------------------------------------------------------------------
# Runs / metrics / trajectories
# ---------------------------------------------------------------------------------------------------------------
class RunCreate(BaseModel):
    name: str = Field(..., max_length=200)
    kind: str = "grpo"
    config: Dict[str, Any] = {}


class RunPatch(BaseModel):
    status: str


class MetricBatch(BaseModel):
    step: int
    values: Dict[str, float]


class TrajBatch(BaseModel):
    step: int
    items: List[Dict[str, Any]]


def run_dict(r: Run) -> Dict[str, Any]:
    return {"id": r.id, "name": r.name, "kind": r.kind, "status": r.status, "config": r.config,
            "created_at": r.created_at.isoformat() if r.created_at else None}


@app.post("/api/runs", dependencies=[Depends(require_key)])
def create_run(body: RunCreate, s=Depends(db)):
    r = Run(name=body.name, kind=body.kind, config=body.config)
    s.add(r)
    s.commit()
    return run_dict(r)


@app.get("/api/runs")
def list_runs(s=Depends(db)):
    last = dict(s.execute(select(Metric.run_id, func.max(Metric.step)).group_by(Metric.run_id)).all())
    return [{**run_dict(r), "last_step": last.get(r.id)} for r in s.scalars(select(Run).order_by(Run.id.desc())).all()]


@app.get("/api/runs/{run_id}")
def get_run(run_id: int, s=Depends(db)):
    r = s.get(Run, run_id)
    if not r:
        raise HTTPException(404, "run not found")
    d = run_dict(r)
    d["keys"] = sorted(set(s.scalars(select(Metric.key).where(Metric.run_id == run_id)).all()))
    return d


@app.patch("/api/runs/{run_id}", dependencies=[Depends(require_key)])
def patch_run(run_id: int, body: RunPatch, s=Depends(db)):
    r = s.get(Run, run_id)
    if not r:
        raise HTTPException(404, "run not found")
    r.status = body.status
    s.commit()
    return run_dict(r)


@app.post("/api/runs/{run_id}/metrics", dependencies=[Depends(require_key)])
def add_metrics(run_id: int, body: MetricBatch, s=Depends(db)):
    if not s.get(Run, run_id):
        raise HTTPException(404, "run not found")
    s.add_all([Metric(run_id=run_id, step=body.step, key=k, value=v) for k, v in body.values.items()])
    s.commit()
    return {"ok": True}


@app.get("/api/runs/{run_id}/metrics")
def get_metrics(run_id: int, keys: Optional[str] = Query(None), s=Depends(db)):
    q = select(Metric).where(Metric.run_id == run_id)
    if keys:
        q = q.where(Metric.key.in_(keys.split(",")))
    series: Dict[str, List[List[float]]] = {}
    for m in s.scalars(q.order_by(Metric.step)).all():
        series.setdefault(m.key, []).append([m.step, m.value])
    return series


@app.post("/api/runs/{run_id}/trajectories", dependencies=[Depends(require_key)])
def add_trajectories(run_id: int, body: TrajBatch, s=Depends(db)):
    s.add_all([TrajectoryRow(run_id=run_id, step=body.step, env=str(t.get("task", {}).get("env", "?")),
                             reward=float(t.get("reward", 0.0)), data=t) for t in body.items])
    s.commit()
    return {"ok": True}


@app.get("/api/runs/{run_id}/trajectories")
def get_trajectories(run_id: int, step: Optional[int] = None, limit: int = Query(50, le=500), s=Depends(db)):
    q = select(TrajectoryRow).where(TrajectoryRow.run_id == run_id)
    if step is not None:
        q = q.where(TrajectoryRow.step == step)
    rows = s.scalars(q.order_by(TrajectoryRow.id.desc()).limit(limit)).all()
    return [{"id": r.id, "step": r.step, "env": r.env, "reward": r.reward, **r.data} for r in rows]


@app.websocket("/ws/runs/{run_id}")
async def stream_metrics(ws: WebSocket, run_id: int):
    await ws.accept()
    last_id = 0
    try:
        while True:
            with SessionLocal() as s:
                rows = s.scalars(select(Metric).where(Metric.run_id == run_id, Metric.id > last_id)
                                 .order_by(Metric.id).limit(5000)).all()
            if rows:
                last_id = rows[-1].id
                await ws.send_json([{"step": m.step, "key": m.key, "value": m.value} for m in rows])
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return


# ---------------------------------------------------------------------------------------------------------------
# Run folders on this machine
# ---------------------------------------------------------------------------------------------------------------
class LocalRunImport(BaseModel):
    names: List[str] = Field(..., min_length=1, max_length=200)


@app.get("/api/local-runs")
def list_local_runs(s=Depends(db)):
    return local_runs.list_folders(s)


@app.post("/api/local-runs/import", dependencies=[Depends(require_key)])
def import_local_runs(body: LocalRunImport, s=Depends(db)):
    folders = local_runs.folders()  # names are looked up here, never joined into a path
    for name in body.names:
        if name not in folders:
            raise HTTPException(404, f"no run folder named {name!r}")
    runs = [local_runs.import_run(s, name, folders[name]) for name in body.names]
    return [run_dict(r) for r in runs if r is not None]


# ---------------------------------------------------------------------------------------------------------------
# Evaluation results (read-only)
# ---------------------------------------------------------------------------------------------------------------
def _read_results(read, *args):
    try:
        return read(*args)
    except results.NotFound as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/results")
def get_results():
    return results.overview()


@app.get("/api/habits")
def get_habits():
    """Slow the first time (it audits two training sets), then cached."""
    from crucible.server import habits

    return habits.overview()


@app.get("/api/results/pairs")
def get_result_pairs(a: str, b: str):
    return _read_results(results.pairs, a, b)


@app.get("/api/results/pairs/{env}/{difficulty}/{seed}")
def get_result_pair(env: str, difficulty: int, seed: int, a: str, b: str):
    return _read_results(results.pair, a, b, env, difficulty, seed)


# ---------------------------------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------------------------------
ALLOWED_JOBS = {"eval", "train-ppo", "train-grpo", "train-sft", "collect-sft"}


class JobCreate(BaseModel):
    kind: str
    args: List[str] = []


def job_dict(j: Job) -> Dict[str, Any]:
    return {"id": j.id, "kind": j.kind, "args": j.args, "status": j.status, "pid": j.pid, "log_path": j.log_path}


@app.post("/api/jobs", dependencies=[Depends(require_key)])
def create_job(body: JobCreate, s=Depends(db)):
    if body.kind not in ALLOWED_JOBS:
        raise HTTPException(400, f"kind must be one of {sorted(ALLOWED_JOBS)}")
    if any(not isinstance(a, str) or len(a) > 512 for a in body.args):
        raise HTTPException(400, "invalid args")
    os.makedirs("logs", exist_ok=True)
    j = Job(kind=body.kind, args=body.args)
    s.add(j)
    s.commit()
    j.log_path = os.path.abspath(f"logs/job_{j.id}.log")
    logf = open(j.log_path, "w")
    proc = subprocess.Popen([sys.executable, "-m", "crucible.cli", body.kind, *body.args],
                            stdout=logf, stderr=subprocess.STDOUT)  # list argv: no shell, no injection
    _procs[j.id] = proc
    j.pid, j.status = proc.pid, "running"
    s.commit()
    return job_dict(j)


_procs: Dict[int, subprocess.Popen] = {}


@app.get("/api/jobs")
def list_jobs(s=Depends(db)):
    jobs = s.scalars(select(Job).order_by(Job.id.desc())).all()
    for j in jobs:
        p = _procs.get(j.id)
        if p is not None and p.poll() is not None and j.status == "running":
            j.status = "succeeded" if p.returncode == 0 else f"failed({p.returncode})"
    s.commit()
    return [job_dict(j) for j in jobs]


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: int, tail: int = 200, s=Depends(db)):
    j = s.get(Job, job_id)
    if not j or not j.log_path or not os.path.exists(j.log_path):
        raise HTTPException(404, "no log")
    with open(j.log_path, encoding="utf-8", errors="replace") as f:
        return {"lines": f.read().splitlines()[-tail:]}


_dist = os.path.join(os.path.dirname(__file__), "..", "..", "web", "dist")
if os.path.isdir(_dist):
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
