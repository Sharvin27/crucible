"""Import run folders (``runs/<name>/{config.json, metrics.jsonl, trajectories.jsonl}``) into the server's tables.

A run reaches the server by itself only when it trains with ``CRUCIBLE_SERVER`` set (see ``crucible.tracking.Tracker``).
Runs trained on another machine come back as folders, which the dashboard could not show before this module.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from collections import deque
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from crucible.server.db import Metric, Run, TrajectoryRow

ROOT = Path(__file__).resolve().parents[2]
IMPORTED = "imported"  # status of runs read from a folder; runs that a trainer logged live are never overwritten
KIND_BY_METRIC = {"train/kept_frac": "grpo", "train/episode_return": "ppo", "sft/loss": "sft"}
MAX_TRAJECTORIES = 200


def runs_dir() -> Path:
    return Path(os.environ.get("CRUCIBLE_RUNS_DIR") or ROOT / "runs")


def folders() -> Dict[str, Path]:
    """Run name -> folder, for direct sub-folders of the runs folder that have a metrics file."""
    root = runs_dir().resolve()
    if not root.is_dir():
        return {}
    return {p.name: p for p in sorted(root.iterdir()) if p.resolve().parent == root and (p / "metrics.jsonl").is_file()}


def read_metrics(folder: Path) -> List[Dict[str, Any]]:
    """Records of the run's latest attempt. A restarted run appends to the same file: when the step number goes back, it
    resumed from a checkpoint or started over, so the records it replaces are dropped instead of drawn twice."""
    rows: List[Dict[str, Any]] = []
    with open(folder / "metrics.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                step = int(rec["step"])
            except (ValueError, KeyError, TypeError):
                continue  # a line cut off by a crash or by a copy in progress
            if rows and step < rows[-1]["step"]:
                rows = [r for r in rows if r["step"] < step]
            rows.append({**rec, "step": step})
    return rows


def _public(value: Any) -> Any:
    """Absolute paths carry user names, so keep only their last two parts."""
    if isinstance(value, str) and (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()):
        return "/".join(PureWindowsPath(value).parts[-2:])
    return value


def _read_config(folder: Path) -> Dict[str, Any]:
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: _public(v) for k, v in config.items()} if isinstance(config, dict) else {}


def _read_trajectories(folder: Path) -> List[Dict[str, Any]]:
    path = folder / "trajectories.jsonl"
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in deque(f, maxlen=MAX_TRAJECTORIES):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def list_folders(s: Session) -> List[Dict[str, Any]]:
    """Each folder with its state: new | changed (imported, but the folder has moved on) | imported | live."""
    known = {r.name: r for r in s.scalars(select(Run).order_by(Run.id))}
    last = dict(s.execute(select(Metric.run_id, func.max(Metric.step)).group_by(Metric.run_id)).all())
    out = []
    for name, folder in folders().items():
        rows, run = read_metrics(folder), known.get(name)
        step = rows[-1]["step"] if rows else None
        if run is None:
            state = "new"
        elif run.status != IMPORTED:
            state = "live"
        else:
            state = "imported" if last.get(run.id) == step else "changed"
        out.append({"name": name, "last_step": step, "records": len(rows), "state": state})
    return out


def import_run(s: Session, name: str, folder: Path) -> Optional[Run]:
    """Create or refresh the run. Returns None if the server already holds it from live logging."""
    run = s.scalar(select(Run).where(Run.name == name).order_by(Run.id.desc()))
    if run is not None and run.status != IMPORTED:
        return None
    if run is None:
        run = Run(name=name)
        s.add(run)
    rows = read_metrics(folder)
    keys = {k for r in rows for k in r}
    run.kind = next((kind for key, kind in KIND_BY_METRIC.items() if key in keys), name.split("-")[0])[:32]
    run.status, run.config = IMPORTED, _read_config(folder)
    if rows and isinstance(rows[0].get("time"), (int, float)):
        run.created_at = dt.datetime.fromtimestamp(rows[0]["time"], dt.timezone.utc)
    s.flush()
    s.execute(delete(Metric).where(Metric.run_id == run.id))
    s.execute(delete(TrajectoryRow).where(TrajectoryRow.run_id == run.id))
    values = {(r["step"], k): float(v) for r in rows for k, v in r.items()
              if k not in ("step", "time") and isinstance(v, (int, float)) and math.isfinite(v)}
    s.add_all([Metric(run_id=run.id, step=step, key=key, value=v) for (step, key), v in values.items()])
    s.add_all([TrajectoryRow(run_id=run.id, step=int(t.get("step", 0)), env=str(t.get("task", {}).get("env", "?")),
                             reward=float(t.get("reward", 0.0)), data=t) for t in _read_trajectories(folder)])
    s.commit()
    return run
