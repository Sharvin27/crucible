"""Grader audit: can this environment be trusted before GPU time is spent on it?

    crucible audit sql                                        # a built-in environment
    crucible audit my_env.py:MyEnv --json report.json         # your own; the exit code is 1 if a check fails

From Python: ``audit(MyEnv).status``. How to prepare your own environment is described in docs/AUDIT.md.
"""

from crucible.audit.checks import CHECKS, audit
from crucible.audit.core import AuditConfig, AuditError, Check, Finding, Report, Task, load_env
from crucible.audit.probes import code_cheats
from crucible.audit.report import render, write_json

__all__ = ["CHECKS", "AuditConfig", "AuditError", "Check", "Finding", "Report", "Task", "audit", "code_cheats",
           "load_env", "render", "write_json"]
