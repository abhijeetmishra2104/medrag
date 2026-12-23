"""Fine-tune the embedder on a free Kaggle GPU: upload the plan, run the notebook, fetch the results.

    uv run python scripts/kaggle_train_embedder.py upload <kaggle-user>
    uv run python scripts/kaggle_train_embedder.py run <kaggle-user> [--resume]
    uv run python scripts/kaggle_train_embedder.py status <kaggle-user>
    uv run python scripts/kaggle_train_embedder.py fetch <kaggle-user> [--model RUN]  # -> data/finetune/runs/

The upload is small (plan, golden pool, package wheel): training rows come from the private dataset
``medrag-train-v1`` and passage text from ``medrag-chunks``, both already on Kaggle. ``fetch`` downloads every
run's ``metrics.json`` and worker logs; ``--model RUN`` also downloads that run's model (about 440 MB).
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
DATASET = "medrag-ft-inputs"
KERNEL = "medrag-train-embedder"
STAGE = ROOT / "data" / "kaggle"
FT = ROOT / "data" / "finetune"

BASE = "BAAI/bge-base-en-v1.5"
# Order matters: worker i of n takes runs i, i+n, ... (balanced by expected length for two GPUs). Finished
# runs (copied from the previous output with --resume) are skipped, so new runs go first.
HN = {"loss": "cached_mnrl", "batch_size": 128}
PLAN = [
    # round 2: harder task (5 hard negatives, sharper temperature), checkpoints picked on the golden dev
    # questions, the batch-size variant without running out of memory, a lower learning rate
    {"name": "hn1-b32", "loss": "cached_mnrl", "hard_negatives": 1, "batch_size": 32},
    {"name": "hn5-n20k-golden", "loss": "cached_mnrl", "hard_negatives": 5, "batch_size": 64,
     "train_rows": 20000, "select_on": "golden"},
    {"name": "hn1-n20k-lr1e5-golden", **HN, "hard_negatives": 1, "train_rows": 20000, "lr": 1e-5,
     "select_on": "golden"},
    {"name": "hn5-n20k-t02-golden", "loss": "cached_mnrl", "hard_negatives": 5, "batch_size": 64,
     "train_rows": 20000, "scale": 50.0, "select_on": "golden"},
    # round 1
    {"name": "base", "base_model": BASE, "train": False},
    {"name": "medcpt", "encoder": "medcpt", "train": False},
    {"name": "hn1", **HN, "hard_negatives": 1},
    {"name": "inbatch", **HN, "hard_negatives": 0},
    {"name": "hn1-n20k", **HN, "hard_negatives": 1, "train_rows": 20000},
    {"name": "hn1-n5k", **HN, "hard_negatives": 1, "train_rows": 5000},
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
    shutil.copy2(FT / "golden_dev_pool.json", stage / "golden_dev_pool.json")
    (stage / "plan.json").write_text(json.dumps({"runs": PLAN}, indent=1))
    (stage / "run_config.json").write_text(json.dumps(RUN_CONFIG, indent=1))
    sh("uv", "build", "--wheel", "--out-dir", str(stage))
    meta = {
        "title": "medrag ft inputs",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Fine-tuning plan, golden evaluation pool and package wheel (private working data).",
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
    shutil.copy2(ROOT / "notebooks" / "train_embedder.ipynb", stage / "train_embedder.ipynb")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "train_embedder.ipynb",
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
    tmp = STAGE / "train_embedder_output"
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
    dest = FT / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    for run_dir in sorted((tmp / "runs").glob("*")):
        shutil.copytree(run_dir, dest / run_dir.name, dirs_exist_ok=True)
        print(run_dir.name, "->", dest / run_dir.name)
    for log in tmp.glob("*.log"):
        shutil.copy2(log, FT / log.name)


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
