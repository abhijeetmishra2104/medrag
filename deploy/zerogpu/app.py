"""MedRAG demo for a free Hugging Face ZeroGPU Space (Gradio). Logic: ``medrag.serve.space``.

Local run, on the CPU, against the local data folders (no download):

    MEDRAG_INDEX__QDRANT_URL=memory uv run --extra serve --with gradio python deploy/zerogpu/app.py

On the Space: ``MEDRAG_DATA_REPO`` (a variable) names the private dataset with the index and ``HF_TOKEN``
(a secret) reads it; the language-model keys are secrets too.
"""

from __future__ import annotations

try:  # on ZeroGPU, `spaces` must be imported before torch
    import spaces

    GPU = spaces.GPU
except ImportError:  # not on a Space
    GPU = None

import os
import time
from pathlib import Path

import gradio as gr

from medrag.serve import space

T0 = time.perf_counter()
DATA = Path(os.environ.get("MEDRAG_SPACE_DATA", "data/space"))
REPO = os.environ.get("MEDRAG_DATA_REPO")
FETCH_S = space.fetch_index(REPO, DATA, os.environ.get("HF_TOKEN")) if REPO else 0.0
if REPO:
    space.configure(DATA)

import torch  # noqa: E402

if GPU is not None and torch.cuda.is_available():
    os.environ.setdefault("MEDRAG_RETRIEVAL__RERANK__DEVICE", "cuda")

from medrag.serve.app import Busy, answer_events, build_service  # noqa: E402

SVC = build_service()
reranker = space.find_reranker(SVC.pipeline.retriever)
if reranker is not None:
    reranker.score = space.on_gpu(reranker.score, GPU)
STARTUP_S = round(time.perf_counter() - T0, 1)
SVC.startup_s = STARTUP_S


def _client(request: gr.Request | None) -> str:
    if request is None:
        return "ip:?"
    fwd = request.headers.get("x-forwarded-for") if request.headers else None
    host = request.client.host if request.client else "?"
    return f"ip:{fwd.split(',')[0].strip() if fwd else host}"


def _footer() -> str:
    left = SVC.daily.remaining if SVC.daily is not None else None
    return space.footer(SVC.versions, left) + f" · start-up {STARTUP_S} s"


async def ask(question: str, request: gr.Request):
    problem = space.check_question(question or "")
    if problem:
        yield problem, "", _footer()
        return
    wait = SVC.limiter.check(_client(request))
    if wait > 0:
        yield (
            f"Too many questions from you in a short time: the free language-model quota is shared. "
            f"Please wait {int(wait) + 1} s.",
            "",
            _footer(),
        )
        return
    try:
        async for answer, sources in space.render(answer_events(SVC, question.strip())):
            yield answer, sources, _footer()
    except Busy:
        yield "The demo is busy with other questions. Please retry in a few seconds.", "", _footer()
    except TimeoutError:
        yield "The language model took too long. Please retry.", "", _footer()


EXAMPLES = [
    "What do randomized trials show about vitamin D and fractures?",
    "Does metformin use lower the risk of colorectal cancer?",
    "What are recent findings on physical activity and depression in older adults?",
]

with gr.Blocks(title="MedRAG — answers from PubMed abstracts") as demo:
    gr.Markdown(
        "## MedRAG\nAsk a research question. The answer cites PubMed abstracts (mostly from 2025).\n\n"
        "**Research answers, not medical advice.** For your own health, talk to a clinician."
    )
    question = gr.Textbox(
        label="Question", lines=2, max_lines=6, max_length=space.MAX_QUESTION_CHARS
    )
    go = gr.Button("Ask", variant="primary")
    answer = gr.Markdown()
    sources = gr.Markdown()
    foot = gr.Markdown(_footer())
    gr.Examples(EXAMPLES, inputs=question)
    go.click(ask, inputs=question, outputs=[answer, sources, foot], concurrency_limit=2)
    question.submit(ask, inputs=question, outputs=[answer, sources, foot], concurrency_limit=2)

if __name__ == "__main__":
    demo.queue(max_size=20).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860))
    )
