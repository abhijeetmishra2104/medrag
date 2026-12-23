"""Fine-tune the reranker on a free Kaggle GPU: upload the plan, run the notebook, fetch the results.

    uv run python scripts/kaggle_train_reranker.py upload <kaggle-user>
    uv run python scripts/kaggle_train_reranker.py run <kaggle-user> [--resume]
    uv run python scripts/kaggle_train_reranker.py status <kaggle-user>
    uv run python scripts/kaggle_train_reranker.py fetch <kaggle-user> [--model RUN]  # -> rerank_runs/

The upload is small (plan, golden rerank set, package wheel): training rows come from the private dataset
``medrag-train-v1`` and passage text from ``medrag-chunks``, both already on Kaggle. ``fetch`` downloads every
run's ``metrics.json`` and worker logs; ``--model RUN`` also downloads that run's model.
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
DATASET = "medrag-rr-inputs"
KERNEL = "medrag-train-reranker"
STAGE = ROOT / "data" / "kaggle"
FT = ROOT / "data" / "finetune"

L6 = "cross-encoder/ms-marco-MiniLM-L6-v2"  # Apache-2.0, 22M parameters
L12 = "cross-encoder/ms-marco-MiniLM-L12-v2"  # Apache-2.0, 33M parameters
# Order matters: worker i of n takes runs i, i+n, ... Finished runs are skipped on --resume.
PLAN = [
    {"name": "l6-mse", "base_model": L6, "loss": "mse_distill", "negatives": 7, "batch_size": 64},
    {"name": "l6-listnet", "base_model": L6, "loss": "listnet_distill", "negatives": 7, "batch_size": 16},
    {"name": "l6-bce", "base_model": L6, "loss": "bce", "negatives": 7, "batch_size": 64},
    {"name": "l12-mse", "base_model": L12, "loss": "mse_distill", "negatives": 7, "batch_size": 64},
    {"name": "minilm-l6", "base_model": L6, "train": False},
    {"name": "minilm-l12", "base_model": L12, "train": False},
    {"name": "medcpt-ce", "base_model": "ncbi/MedCPT-Cross-Encoder", "train": False},
]  # fmt: skip
RUN_CONFIG = {
    "name": DATASET,
    "pip": ["sentence-transformers==6.3.0", "datasets", "accelerate"],
    "time_budget": 9 * 3600,  # no new run starts after 9 h; Kaggle stops a session at 12 h
}


def sh(*args: str) -> None:
    print("$", " ".join(args), file=sys.stderr)
    subprocess.run(args, check=True, text=True)


def upload(user: str) -> None:
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(FT / "golden_dev_rerank30.json", stage / "golden_dev_rerank30.json")
    (stage / "plan.json").write_text(json.dumps({"runs": PLAN}, indent=1))
    (stage / "run_config.json").write_text(json.dumps(RUN_CONFIG, indent=1))
    sh("uv", "build", "--wheel", "--out-dir", str(stage))
    meta = {
        "title": "medrag rr inputs",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Reranker plan, golden rerank set and package wheel (private working data).",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    status = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if status.returncode == 0 and "ready" in status.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", "update")
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))


def run(user: str, resume: bool) -> None:
    stage = STAGE / KERNEL
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(ROOT / "notebooks" / "train_reranker.ipynb", stage / "train_reranker.ipynb")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "train_reranker.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/{DATASET}",
            f"{user}/medrag-train-v1",
            f"{user}/medrag-chunks",
        ],
        "kernel_sources": [f"{user}/{KERNEL}"] if resume else [],
        "competition_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sh(KAGGLE, "kernels", "push", "-p", str(stage))


def fetch(user: str, models: list[str]) -> None:
    tmp = STAGE / "train_reranker_output"
    tmp.mkdir(parents=True, exist_ok=True)
    pattern = r"(metrics\.json|error\.txt|worker-\d+\.log|\.log)$"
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
    for name in models:
        sh(
            KAGGLE, "kernels", "output", f"{user}/{KERNEL}", "-p", str(tmp), "-o",
            "--file-pattern", rf"runs/{name}/model/",
        )  # fmt: skip
    dest = FT / "rerank_runs"
    dest.mkdir(parents=True, exist_ok=True)
    for run_dir in sorted((tmp / "runs").glob("*")):
        shutil.copytree(run_dir, dest / run_dir.name, dirs_exist_ok=True)
        print(run_dir.name, "->", dest / run_dir.name)
    for log in tmp.glob("*.log"):
        shutil.copy2(log, FT / f"rerank-{log.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", action="append", default=[], help="also download this run's model")
    a = ap.parse_args()
    if a.action == "upload":
        upload(a.user)
    elif a.action == "run":
        run(a.user, a.resume)
    elif a.action == "status":
        sh(KAGGLE, "kernels", "status", f"{a.user}/{KERNEL}")
    else:
        fetch(a.user, a.model)


if __name__ == "__main__":
    main()
