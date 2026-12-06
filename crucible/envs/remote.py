"""Client for remote environments served by the Crucible API (envs-as-a-service).

    env = RemoteEnv("sql", base_url="http://env-server:8080")
    task = env.reset(seed=3); res = env.step('<tool>{"name": "list_tables", "arguments": {}}</tool>')
"""

from __future__ import annotations

import os
from typing import Optional

import httpx

from crucible.envs.base import Env, StepResult


class RemoteEnv(Env):
    def __init__(self, env_name: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 timeout: float = 60.0, client: Optional[httpx.Client] = None):
        self.name = env_name
        headers = {"x-api-key": api_key or os.environ.get("CRUCIBLE_API_KEY", "")}
        self.client = client or httpx.Client(base_url=base_url or os.environ.get("CRUCIBLE_SERVER",
                                                                                   "http://localhost:8080"),
                                             timeout=timeout, headers=headers)
        self.sid: Optional[str] = None
        self._system = ""
        self.done = True

    def reset(self, seed: int = 0, split: str = "train", difficulty: int = 1) -> str:
        self.close()
        r = self.client.post(f"/api/envs/{self.name}/sessions",
                             json={"seed": seed, "split": split, "difficulty": difficulty})
        r.raise_for_status()
        d = r.json()
        self.sid, self._system, self.max_turns, self.done = d["session_id"], d["system_prompt"], d["max_turns"], False
        return d["observation"]

    def system_prompt(self) -> str:
        return self._system

    def step(self, action: str) -> StepResult:
        r = self.client.post(f"/api/sessions/{self.sid}/step", json={"action": action})
        r.raise_for_status()
        res = StepResult(**r.json())
        self.done = res.done
        return res

    def close(self) -> None:
        if self.sid:
            try:
                self.client.delete(f"/api/sessions/{self.sid}")
            except httpx.HTTPError:
                pass
            self.sid = None
