"""Record first-pass screening verdicts on the golden set, before the human review.

    uv run python scripts/apply_screen.py verdicts1.jsonl [verdicts2.jsonl ...]
    uv run python scripts/apply_screen.py --second decisions1.jsonl [...]   # second-model decisions
    add --dry-run to check the files without saving

Each line: {"id", "verdict": ok|edit|flag|reject, "note", plus the new "question" / "gold_answer" /
"key_facts" for edits}. Every question in the set must get exactly one verdict. The human review status
is not changed; afterwards `medrag eval review --flagged` shows the questions that need a person.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from medrag.eval.golden import NEEDS_HUMAN, apply_screen, apply_second, load_golden, save_golden

GOLDEN = Path("eval/golden/golden_v1.jsonl")


def main(args: list[str]) -> None:
    second = "--second" in args
    dry = "--dry-run" in args
    paths = [a for a in args if not a.startswith("--")]
    verdicts = [
        json.loads(line)
        for p in paths
        for line in Path(p).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = load_golden(GOLDEN, include_rejected=True)
    seen = Counter(v["id"] for v in verdicts)
    dupes = [q for q, n in seen.items() if n > 1]
    # Screening covers every question; the second review covers those the screening sent on.
    expected = {i.id for i in items if not second or i.review.screen in NEEDS_HUMAN}
    if second:
        expected -= {i.id for i in items if i.review.status != "unreviewed"}
    missing = sorted(expected - set(seen))
    if dupes or missing:
        sys.exit(f"duplicate verdicts: {dupes}; questions without a verdict: {missing}")
    counts = apply_second(items, verdicts) if second else apply_screen(items, verdicts)
    field = "second" if second else "screen"
    if not dry:
        save_golden(items, GOLDEN)
    print(f"{'checked (not saved)' if dry else 'wrote'} {GOLDEN}: {counts}")
    for qtype in sorted({i.qtype for i in items}):
        c = Counter(getattr(i.review, field) for i in items if i.qtype == qtype)
        print(f"  {qtype:16} {dict(c)}")


if __name__ == "__main__":
    main(sys.argv[1:])
