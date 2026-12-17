"""Append result rows to ``docs/RESULTS.md``: each row gets the next id of its table, the date, the
commit that produced it and the command that was run. Past rows are never edited."""

from __future__ import annotations

import re
import subprocess
from datetime import date
from pathlib import Path

RESULTS_PATH = Path("docs/RESULTS.md")


def git_commit() -> str:
    """Short hash of HEAD, with ``-dirty`` when tracked files (other than the results file) have
    uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            # The results file itself changes as rows are added; it does not make a run "dirty".
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                ":!docs/RESULTS.md",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def append_row(
    section: str, prefix: str, cells: list[str], path: Path = RESULTS_PATH, today: str | None = None
) -> str:
    """Add ``| <prefix><n> | <date> | cells... |`` at the end of the first table under ``## section``.

    Returns the new row id. ``cells`` are the columns after ID and Date, in table order.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        head = next(i for i, line in enumerate(lines) if line.strip() == f"## {section}")
    except StopIteration:
        raise ValueError(f"{path} has no section '## {section}'") from None
    sep = next(i for i in range(head + 1, len(lines)) if re.match(r"^\|\s*-", lines[i]))
    end = sep + 1
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    numbers = [
        int(m.group(1))
        for line in lines[sep + 1 : end]
        if (m := re.match(rf"^\|\s*{re.escape(prefix)}(\d+)\s*\|", line))
    ]
    row_id = f"{prefix}{max(numbers, default=0) + 1}"
    clean = [c.replace("|", "\\|").replace("\n", " ") for c in cells]
    row = "| " + " | ".join([row_id, today or date.today().isoformat(), *clean]) + " |"
    lines.insert(end, row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return row_id


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or value != value:  # NaN
        return "n/a"
    return f"{value:.{digits}f}"
