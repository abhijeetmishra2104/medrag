"""Re-embed the corpus with a fine-tuned model and benchmark embedders on a free Kaggle GPU.

    uv run python scripts/kaggle_benchmark.py upload <kaggle-user> --embed RUN --model RUN [--model RUN ...]
    uv run python scripts/kaggle_benchmark.py run <kaggle-user>
    uv run python scripts/kaggle_benchmark.py status <kaggle-user>
    uv run python scripts/kaggle_benchmark.py fetch <kaggle-user> [--vectors]

``--embed RUN`` re-embeds every chunk with that fine-tuned run's model; ``--model RUN`` adds a fine-tuned run
to the benchmarked models (the base model and MedCPT are always included). Models come from the output of the
``medrag-train-embedder`` notebook. ``fetch`` downloads the benchmark files to ``data/finetune/bench/`` and,
with ``--vectors``, the new vectors to ``data/vectors/<run>/`` (about 0.9 GB).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
DATASET = "medrag-ft-eval"
KERNEL = "medrag-embed-benchmark"
TRAIN_KERNEL = "medrag-train-embedder"
STAGE = ROOT / "data" / "kaggle"
FT = ROOT / "data" / "finetune"


def sh(*args: str) -> None:
    print("$", " ".join(args), file=sys.stderr)
    subprocess.run(args, check=True, text=True)


def upload(user: str, embed: str | None, runs: list[str]) -> None:
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    pools = ["golden_dev_pool.json", "golden_test_pool.json"]
    for p in pools:
        shutil.copy2(FT / p, stage / p)
    models = [
        {"name": "base", "kind": "st", "path": "BAAI/bge-base-en-v1.5"},
        {"name": "medcpt", "kind": "medcpt"},
        *[{"name": r, "kind": "st", "run": r} for r in runs],
    ]
    config = {
        "name": DATASET,
        "embed_corpus": embed,
        "models": models,
        "pools": pools,
        "pip": ["sentence-transformers==6.3.0", "qdrant-client"],
    }
    (stage / "eval_config.json").write_text(json.dumps(config, indent=1))
    sh("uv", "build", "--wheel", "--out-dir", str(stage))
    meta = {
        "title": "medrag ft eval",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Embedder benchmark plan, golden pools and package wheel (private working data).",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    status = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if status.returncode == 0 and "ready" in status.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", "update")
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))


def run(user: str) -> None:
    stage = STAGE / KERNEL
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(
        ROOT / "notebooks" / "embed_and_benchmark.ipynb", stage / "embed_and_benchmark.ipynb"
    )
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "embed_and_benchmark.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}", f"{user}/medrag-chunks"],
        "kernel_sources": [f"{user}/{TRAIN_KERNEL}"],
        "competition_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sh(KAGGLE, "kernels", "push", "-p", str(stage))


def fetch(user: str, vectors: bool) -> None:
    tmp = STAGE / "benchmark_output"
    tmp.mkdir(parents=True, exist_ok=True)
    pattern = r"(bench/[^/]+\.json|gpu-\d+\.log|models\.json|\.log)$"
    sh(
        KAGGLE,
        "kernels",
        "output",
        f"{user}/{KERNEL}",
        "-p",
        str(tmp),
        "-o",
        "--file-pattern",
        pattern,
    )
    dest = FT / "bench"
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted((tmp / "bench").glob("*.json")):
        shutil.copy2(f, dest / f.name)
    print(len(list(dest.glob("*.json"))), "benchmark files ->", dest)
    if vectors:
        sh(
            KAGGLE, "kernels", "output", f"{user}/{KERNEL}", "-p", str(tmp), "-o",
            "--file-pattern", r"vectors/",
        )  # fmt: skip
        config = json.loads((STAGE / DATASET / "eval_config.json").read_text())
        out = ROOT / "data" / "vectors" / f"ft-{config['embed_corpus']}"
        shutil.copytree(tmp / "vectors", out, dirs_exist_ok=True)
        print("vectors ->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user")
    ap.add_argument("--embed", default=None, help="fine-tuned run whose model re-embeds the corpus")
    ap.add_argument("--model", action="append", default=[], help="fine-tuned run to benchmark")
    ap.add_argument("--vectors", action="store_true")
    a = ap.parse_args()
    if a.action == "upload":
        upload(a.user, a.embed, a.model)
    elif a.action == "run":
        run(a.user)
    elif a.action == "status":
        sh(KAGGLE, "kernels", "status", f"{a.user}/{KERNEL}")
    else:
        fetch(a.user, a.vectors)


if __name__ == "__main__":
    main()
