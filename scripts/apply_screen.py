"""Record first-pass screening verdicts on the golden set, before the human review.

    uv run python scripts/apply_screen.py verdicts1.jsonl [verdicts2.jsonl ...]

Each line: {"id", "verdict": ok|edit|flag|reject, "note", plus the new "question" / "gold_answer" /
"key_facts" for edits}. Every question in the set must get exactly one verdict. The human review status
is not changed; afterwards `medrag eval review --flagged` shows the questions that need a person.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from medrag.eval.golden import apply_screen, load_golden, save_golden

GOLDEN = Path("eval/golden/golden_v1.jsonl")


def main(paths: list[str]) -> None:
    verdicts = [
        json.loads(line)
        for p in paths
        for line in Path(p).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = load_golden(GOLDEN, include_rejected=True)
    seen = Counter(v["id"] for v in verdicts)
    dupes = [q for q, n in seen.items() if n > 1]
    missing = sorted({i.id for i in items} - set(seen))
    if dupes or missing:
        sys.exit(f"duplicate verdicts: {dupes}; questions without a verdict: {missing}")
    counts = apply_screen(items, verdicts)
    save_golden(items, GOLDEN)
    print(f"wrote {GOLDEN}: {counts}")
    for qtype in sorted({i.qtype for i in items}):
        c = Counter(i.review.screen for i in items if i.qtype == qtype)
        print(f"  {qtype:16} {dict(c)}")


if __name__ == "__main__":
    main(sys.argv[1:])
