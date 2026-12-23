"""Draw docs/architecture.svg (the source of the diagram; no drawing tool needed).

uv run python docs/architecture.py
"""

from __future__ import annotations

from html import escape
from itertools import pairwise
from pathlib import Path

W, H = 1240, 580
BOX_W, BOX_H = 170, 84
INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
OFFLINE, ONLINE, EVAL = "#eef6ff", "#effaf1", "#fff8e6"
OFFLINE_EDGE, ONLINE_EDGE, EVAL_EDGE = "#54aeff", "#4ac26b", "#d4a72c"

parts: list[str] = []


def box(
    x: float, y: float, title: str, lines: list[str], fill: str, edge: str, w: float = BOX_W
) -> None:
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{BOX_H}" rx="8" fill="{fill}" stroke="{edge}" '
        'stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{x + w / 2}" y="{y + 24}" text-anchor="middle" font-weight="600" fill="{INK}">'
        f"{escape(title)}</text>"
    )
    for i, line in enumerate(lines):
        parts.append(
            f'<text x="{x + w / 2}" y="{y + 44 + 16 * i}" text-anchor="middle" font-size="12" '
            f'fill="{MUTED}">{escape(line)}</text>'
        )


def arrow(x1: float, y1: float, x2: float, y2: float, dashed: bool = False) -> None:
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    parts.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{LINE}" stroke-width="1.6"{dash} '
        'marker-end="url(#head)"/>'
    )


def band(y: float, h: float, label: str, fill: str, edge: str) -> None:
    parts.append(
        f'<rect x="16" y="{y}" width="{W - 32}" height="{h}" rx="12" fill="{fill}" fill-opacity="0.45" '
        f'stroke="{edge}" stroke-opacity="0.5"/>'
    )
    parts.append(f'<text x="32" y="{y + 22}" font-weight="600" fill="{INK}">{escape(label)}</text>')


# Offline: build the corpus and the indexes once.
band(16, 214, "Offline — build the corpus and indexes once", OFFLINE, OFFLINE_EDGE)
xs = [36, 236, 436, 636, 866]
y1 = 52
box(
    xs[0],
    y1,
    "PubMed baseline",
    ["NLM yearly XML files", "checksums verified"],
    "#fff",
    OFFLINE_EDGE,
)
box(xs[1], y1, "Ingest", ["clean, filter, dedupe", "264,503 abstracts"], "#fff", OFFLINE_EDGE)
box(xs[2], y1, "Chunk", ["≤ 512 tokens", "299,573 chunks"], "#fff", OFFLINE_EDGE)
box(xs[3], y1, "Embed", ["bge-base-en-v1.5", "free Kaggle T4 GPU"], "#fff", OFFLINE_EDGE)
box(xs[4], y1, "Dense index", ["Qdrant (int8 HNSW)", "or in-memory exact"], "#fff", OFFLINE_EDGE)
box(
    xs[4],
    y1 + 100,
    "Keyword index",
    ["BM25, biomedical", "tokens (IL-6 = IL6)"],
    "#fff",
    OFFLINE_EDGE,
)
for a, b in pairwise(xs):
    arrow(a + BOX_W, y1 + BOX_H / 2, b - 4, y1 + BOX_H / 2)
# chunk -> BM25
parts.append(
    f'<path d="M {xs[2] + BOX_W / 2} {y1 + BOX_H} V {y1 + 100 + BOX_H / 2} H {xs[4] - 4}" fill="none" '
    f'stroke="{LINE}" stroke-width="1.6" marker-end="url(#head)"/>'
)
box(
    1066,
    y1,
    "Model cards",
    ["fine-tuned embedder", "and reranker: tried,", "not adopted"],
    "#fff",
    LINE,
    w=150,
)

# Online: answer one question.
band(246, 176, "Online — answer one question", ONLINE, ONLINE_EDGE)
y2 = 290
steps = [
    ("Question", ["guardrails: refuse", "personal advice"]),
    ("Hybrid search", ["dense + BM25", "weighted 0.6, 100 + 100"]),
    ("Rerank", ["MedCPT cross-encoder", "top 30 chunks"]),
    ("Pick papers", ["merge chunks per paper", "best 6 papers"]),
    ("Write answer", ["Groq → NVIDIA → Gemini", "free tiers, cited [n]"]),
    ("Check", ["citations valid?", "claims supported?"]),
]
x = 36
step_x = []
for title, lines in steps:
    box(x, y2, title, lines, "#fff", ONLINE_EDGE, w=168)
    step_x.append(x)
    x += 198
for a, b in pairwise(step_x):
    arrow(a + 168, y2 + BOX_H / 2, b - 4, y2 + BOX_H / 2)
# indexes feed the hybrid search
parts.append(
    f'<path d="M {xs[4] + BOX_W / 2} {y1 + 100 + BOX_H} V 238 H {step_x[1] + 120} V {y2 - 4}" fill="none" '
    f'stroke="{LINE}" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#head)"/>'
)
parts.append(
    f'<text x="{step_x[1] + 132}" y="234" font-size="12" fill="{MUTED}">search both indexes</text>'
)
parts.append(
    f'<text x="{step_x[1] + 96}" y="{y2 + BOX_H + 26}" font-size="12" fill="{MUTED}">'
    "streamed (FastAPI or Gradio): papers first, then the answer, then the checked citations</text>"
)

# Evaluation and CI.
band(438, 126, "Evaluation and CI — every change is measured before it is kept", EVAL, EVAL_EDGE)
evals = [
    ("Golden set", ["236 questions, dev / test", "6 question types"]),
    ("Pooled labels", ["new top-10 papers judged", "before any comparison"]),
    ("Metrics + tests", ["recall, nDCG, answers;", "paired bootstrap, p"]),
    ("CI gate", ["fixture index, replayed", "replies; fails on drops"]),
]
x = 150
for title, lines in evals:
    box(x, 470, title, lines, "#fff", EVAL_EDGE, w=200)
    x += 250

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="14">'
    '<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker></defs>'
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(parts) + "</svg>\n"
)
Path(__file__).with_suffix(".svg").write_text(svg)
print(f"wrote {Path(__file__).with_suffix('.svg')}")
