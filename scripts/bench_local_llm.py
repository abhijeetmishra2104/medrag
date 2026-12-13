"""Measure local Ollama models on this machine: speed, memory and a sample answer.

Each model is loaded alone (all others are unloaded first), so memory numbers are not mixed up.
Usage:
    uv run python scripts/bench_local_llm.py qwen3:4b-instruct qwen3:4b qwen3:4b+think llama3.2:3b

A name ending in "+think" runs a thinking model with thinking on; plain "qwen3:4b" runs it with
thinking off. Results are printed and saved to artifacts/bench_local_llm.json.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from medrag.config import ProviderSettings
from medrag.llm.providers import OllamaProvider

BASE = "http://localhost:11434"
RUNS = 3
ABSTRACT = (
    "[PMID 1] Background: Metformin is first-line therapy for type 2 diabetes. Methods: We randomised "
    "412 adults with type 2 diabetes to metformin or placebo for 24 weeks and measured HbA1c and body "
    "weight. Results: Metformin lowered HbA1c by 1.1 percentage points versus placebo (95% CI 0.8 to "
    "1.4) and reduced weight by 2.1 kg. Gastrointestinal side effects occurred in 23% of the metformin "
    "group and 9% of the placebo group. Conclusion: Metformin improved glycaemic control with modest "
    "weight loss and more gastrointestinal side effects.\n"
    "[PMID 2] We studied 1,050 patients starting metformin in routine care. Vitamin B12 deficiency "
    "developed in 7% after four years, more often at higher doses."
)
MESSAGES = [
    {
        "role": "system",
        "content": "Answer only from the given abstracts. Cite each claim as [PMID n]. "
        "If the abstracts do not answer the question, say so.",
    },
    {
        "role": "user",
        "content": f"Abstracts:\n{ABSTRACT}\n\nQuestion: What are the benefits and side effects of "
        "metformin in type 2 diabetes?",
    },
]
PARAMS = {"temperature": 0.0, "max_tokens": 1024, "seed": 1}


def unload_all() -> None:
    for m in httpx.get(f"{BASE}/api/ps").json().get("models", []):
        httpx.post(f"{BASE}/api/generate", json={"model": m["name"], "keep_alive": 0})
    for _ in range(20):
        if not httpx.get(f"{BASE}/api/ps").json().get("models"):
            return
        time.sleep(0.5)


def memory_free_pct() -> int | None:
    out = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True
    )
    return int(out.stdout.strip()) if out.returncode == 0 else None


def bench(spec: str) -> dict:
    model, think = (spec.removesuffix("+think"), True) if spec.endswith("+think") else (spec, None)
    extra: dict[str, object] = {}
    if model.startswith("qwen3:4b") and model != "qwen3:4b-instruct":
        extra["think"] = bool(think)  # qwen3:4b is a hybrid model: thinking is a switch
    settings = ProviderSettings(
        kind="ollama", base_url=BASE, model=model, timeout_s=600, keep_alive="5m", extra_body=extra
    )
    provider = OllamaProvider("ollama", settings)

    unload_all()
    free_before = memory_free_pct()
    runs = []
    for i in range(RUNS):
        start = time.perf_counter()
        response = provider.generate(MESSAGES, PARAMS)
        wall = time.perf_counter() - start
        s = provider.last_stats
        runs.append(
            {
                "wall_s": round(wall, 2),
                "load_s": round(s.get("load_duration", 0) / 1e9, 2),
                "prompt_tokens": s.get("prompt_eval_count"),
                "prompt_tok_per_s": round(
                    s["prompt_eval_count"] / (s["prompt_eval_duration"] / 1e9), 1
                )
                if s.get("prompt_eval_duration")
                else None,
                "gen_tokens": s.get("eval_count"),
                "gen_tok_per_s": round(s["eval_count"] / (s["eval_duration"] / 1e9), 1),
                "answer_chars": len(response.text),
            }
        )
        if i == 0:
            answer = response.text
    loaded = httpx.get(f"{BASE}/api/ps").json().get("models", [])
    size_gb = round(sum(m.get("size", 0) for m in loaded) / 1e9, 2)
    warm = runs[1:]  # first run includes loading the model from disk
    return {
        "model": spec,
        "ollama_size_gb": size_gb,
        "memory_free_pct_before": free_before,
        "memory_free_pct_loaded": memory_free_pct(),
        "cold_wall_s": runs[0]["wall_s"],
        "cold_load_s": runs[0]["load_s"],
        "warm_wall_s_median": statistics.median(r["wall_s"] for r in warm),
        "gen_tok_per_s_median": statistics.median(r["gen_tok_per_s"] for r in warm),
        "prompt_tok_per_s_median": statistics.median(r["prompt_tok_per_s"] or 0 for r in warm),
        "gen_tokens": runs[0]["gen_tokens"],
        "runs": runs,
        "answer": answer,
    }


def main(specs: list[str]) -> None:
    results = [bench(s) for s in specs]
    unload_all()
    out = Path("artifacts/bench_local_llm.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    cols = [
        "model",
        "ollama_size_gb",
        "cold_wall_s",
        "warm_wall_s_median",
        "gen_tok_per_s_median",
        "prompt_tok_per_s_median",
        "gen_tokens",
        "memory_free_pct_before",
        "memory_free_pct_loaded",
    ]
    print(" | ".join(cols))
    for r in results:
        print(" | ".join(str(r[c]) for c in cols))
    for r in results:
        print(f"\n=== {r['model']} ===\n{r['answer']}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3:4b-instruct", "qwen3:4b", "qwen3:4b+think"])
