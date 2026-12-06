"""Experiment tracking: local JSONL (always) + Crucible server (optional) + Weights & Biases (optional)."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class Tracker:
    def __init__(self, run_name: str, config: Dict[str, Any], out_dir: str = "runs", kind: str = "grpo",
                 server_url: Optional[str] = None, api_key: Optional[str] = None, use_wandb: bool = False,
                 project: str = "crucible"):
        self.run_name = run_name
        self.dir = os.path.join(out_dir, run_name)
        os.makedirs(self.dir, exist_ok=True)
        self._metrics = open(os.path.join(self.dir, "metrics.jsonl"), "a", encoding="utf-8")
        self._trajs = open(os.path.join(self.dir, "trajectories.jsonl"), "a", encoding="utf-8")
        with open(os.path.join(self.dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)
        self.server_url = server_url or os.environ.get("CRUCIBLE_SERVER")
        self.api_key = api_key or os.environ.get("CRUCIBLE_API_KEY", "")
        self.run_id: Optional[int] = None
        self._client = None
        if self.server_url:
            try:
                import httpx

                self._client = httpx.Client(base_url=self.server_url, timeout=10,
                                            headers={"x-api-key": self.api_key} if self.api_key else {})
                r = self._client.post("/api/runs", json={"name": run_name, "kind": kind, "config": config})
                r.raise_for_status()
                self.run_id = r.json()["id"]
            except Exception as e:  # tracking must never kill training
                log.warning("could not register run with server: %s", e)
                self._client = None
        self.wandb = None
        if use_wandb:
            import wandb

            self.wandb = wandb.init(project=project, name=run_name, config=config)

    def log(self, metrics: Dict[str, float], step: int) -> None:
        rec = {"step": step, "time": time.time(), **metrics}
        self._metrics.write(json.dumps(rec, default=float) + "\n")
        self._metrics.flush()
        if self._client and self.run_id is not None:
            try:
                self._client.post(f"/api/runs/{self.run_id}/metrics",
                                  json={"step": step, "values": {k: float(v) for k, v in metrics.items()}})
            except Exception as e:
                log.debug("metric push failed: %s", e)
        if self.wandb:
            self.wandb.log(metrics, step=step)

    def log_trajectories(self, trajs: List[Dict[str, Any]], step: int) -> None:
        for t in trajs:
            self._trajs.write(json.dumps({"step": step, **t}, default=str) + "\n")
        self._trajs.flush()
        if self._client and self.run_id is not None:
            try:
                self._client.post(f"/api/runs/{self.run_id}/trajectories", json={"step": step, "items": trajs})
            except Exception as e:
                log.debug("trajectory push failed: %s", e)

    def finish(self, status: str = "finished") -> None:
        if self._client and self.run_id is not None:
            try:
                self._client.patch(f"/api/runs/{self.run_id}", json={"status": status})
            except Exception:
                pass
        self._metrics.close()
        self._trajs.close()
        if self.wandb:
            self.wandb.finish()
