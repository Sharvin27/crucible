"""Terminal and JSON output of an audit."""

from __future__ import annotations

import json
import os
import sys
import textwrap
from typing import Any, Dict, List

from crucible import __version__
from crucible.audit.core import FAIL, PASS, SKIP, WARN, Finding, Report
from crucible.audit.probes import short

VERDICT = {
    PASS: "PASS. No problem found. An audit can show that a grader is broken, not that it is perfect.",
    WARN: "WARN. Usable, but read the warnings before you trust a score.",
    FAIL: "FAIL. Do not train on this yet: a policy can earn reward without doing the task, or the score means nothing.",
}
COLOR = {PASS: "32", WARN: "33", FAIL: "31", SKIP: "90"}


def _paint(text: str, status: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{COLOR[status]}m{text}\033[0m"


def _wrap(text: str, width: int, indent: int) -> str:
    return textwrap.fill(text, width, subsequent_indent=" " * indent, break_long_words=False).lstrip()


def _reproduce(f: Finding) -> str:
    if f.task is None:
        return ""
    sent = "; send " + " then ".join(short(m, 110) for m in f.messages) if f.messages else ""
    return f"reproduce: {f.task}{sent}"


def render(report: Report, width: int = 110) -> str:
    c = report.config
    lines = [f"Audit of {report.env}: {c.tasks} graded tasks per split and difficulty, difficulties "
             f"{', '.join(map(str, c.difficulties))}, {report.seconds:.0f} s", ""]
    for check in report.checks:
        head = f"  {check.name:<16} {_paint(f'{check.status.upper():<4}', check.status)}  "
        lines.append(head + _wrap(" " * 25 + check.summary, width, 25))
    problems = [(check, f) for check in report.checks for f in check.findings]
    if problems:
        lines += ["", "Findings"]
    for check, f in problems:
        lines.append(_wrap(f"  {f.status.upper()} {check.name}: {f.message}", width, 7).join(["  ", ""]))
        if _reproduce(f):
            lines.append("       " + _reproduce(f))
    return "\n".join([*lines, "", "Verdict: " + _wrap(VERDICT[report.status], width, 0)])


def to_json(reports: List[Report]) -> Dict[str, Any]:
    return {"crucible_version": __version__, "passed": all(r.status != FAIL for r in reports),
            "results": [r.to_dict() for r in reports]}


def write_json(reports: List[Report], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_json(reports), f, indent=2)
