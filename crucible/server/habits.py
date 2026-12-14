"""Data for the Habits page: which wrong methods each training set punishes, and which ones the evaluated models use.

Computed from the environments and the files in the results folder, once per server process and file version.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Tuple

from crucible.audit import AuditConfig, audit, load_env
from crucible.audit.checks import CHECKS
from crucible.audit.diagnose import diagnose, to_dict
from crucible.server import results

TRAINING_SETS = ("sql", "sql_fixed")


@lru_cache(maxsize=8)
def training(env: str) -> Dict[str, Any]:
    cfg = AuditConfig(difficulties=(1, 2, 3), tasks=20)
    check = audit(load_env(env), cfg, skip=set(CHECKS) - {"habits"}).check("habits")
    return {"env": env, "tasks": 10 * cfg.tasks * len(cfg.difficulties), "habits": check.metrics["habits"]}


@lru_cache(maxsize=64)
def _diagnosis(path: str, mtime: int, size: int) -> Tuple[Dict[str, Any], ...]:
    return tuple(to_dict(diagnose(results._parse(path, mtime, size))))


def overview() -> Dict[str, Any]:
    models: List[Dict[str, Any]] = []
    for m in results.overview()["models"]:
        if m["status"] != "ready" or m["k"] != 1:
            continue
        key = results._cache_key(results.files()[m["id"]])
        for row in _diagnosis(*key):
            if row["affected"]:  # environments without known habits have nothing to show
                models.append({**{k: m[k] for k in ("id", "family", "label", "detail", "recipe")}, **row})
    return {"training": [training(env) for env in TRAINING_SETS], "models": models}
