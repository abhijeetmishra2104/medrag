"""Write synthetic training queries on a free Kaggle GPU: upload passages, run the notebook, fetch shards.

    uv run python scripts/kaggle_generate.py upload <kaggle-user> --plan pilot|full [--model M]
    uv run python scripts/kaggle_generate.py run <kaggle-user> [--resume]
    uv run python scripts/kaggle_generate.py status <kaggle-user>
    uv run python scripts/kaggle_generate.py fetch <kaggle-user>      # -> data/trainset/generated/<job>/

``pilot`` writes queries for the first 192 sampled passages with each candidate model and probes the
cross-encoder's speed; ``full`` runs one model over every sampled passage. ``--resume`` attaches the previous
run's output so finished shards are copied instead of generated again.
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
DATASET = "medrag-trainset-gen"
KERNEL = "medrag-generate-queries"
STAGE = ROOT / "data" / "kaggle"
PASSAGES = ROOT / "data" / "trainset" / "passages.parquet"
OUT = ROOT / "data" / "trainset" / "generated"

CANDIDATES = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",  # Apache-2.0
    "phi4-mini": "microsoft/Phi-4-mini-instruct",  # MIT
}


def plan(name: str, model: str | None) -> dict:
    if name == "pilot":
        jobs = [
            {"name": f"pilot-{short}", "model": m, "limit": 192, "shard_size": 96, "batch_size": 32}
            for short, m in CANDIDATES.items()
        ]
        return {"name": DATASET, "plan": "pilot", "jobs": jobs, "ce_probe": {"pairs": 1024}}
    model = model or CANDIDATES["qwen3-4b"]
    job = {
        "name": "full",
        "model": model,
        "shard_size": 500,
        "batch_size": 48,
        "time_budget": 11
        * 3600,  # Kaggle stops a session at 12 h; stop early so the shards are saved
    }
    return {"name": DATASET, "plan": "full", "jobs": [job]}


def sh(*args: str) -> None:
    print("$", " ".join(args), file=sys.stderr)
    subprocess.run(args, check=True, text=True)


def upload(user: str, plan_name: str, model: str | None) -> None:
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(PASSAGES, stage / "passages.parquet")
    (stage / "run_config.json").write_text(json.dumps(plan(plan_name, model), indent=1))
    sh("uv", "build", "--wheel", "--out-dir", str(stage))
    meta = {
        "title": "medrag trainset gen",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Sampled PubMed passages for synthetic query generation (private working data). "
        "Source: U.S. National Library of Medicine.",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    status = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if status.returncode == 0 and "ready" in status.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", plan_name)
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))  # private unless --public is passed


def run(user: str, resume: bool) -> None:
    stage = STAGE / KERNEL
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(ROOT / "notebooks" / "generate_queries.ipynb", stage / "generate_queries.ipynb")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "generate_queries.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}"],
        "kernel_sources": [f"{user}/{KERNEL}"] if resume else [],
        "competition_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sh(KAGGLE, "kernels", "push", "-p", str(stage))


def fetch(user: str) -> None:
    tmp = STAGE / "generate_output"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sh(KAGGLE, "kernels", "output", f"{user}/{KERNEL}", "-p", str(tmp), "-o")
    OUT.mkdir(parents=True, exist_ok=True)
    for job in sorted(p for p in tmp.iterdir() if p.is_dir()):
        target = OUT / job.name
        target.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(job.glob("*")):
            shutil.copy2(f, target / f.name)
            n += f.name.startswith("queries-")
        print(f"{job.name}: {n} shards -> {target}")
    if (tmp / "ce_probe.json").exists():
        shutil.copy2(tmp / "ce_probe.json", OUT / "ce_probe.json")
        print("ce_probe.json ->", OUT / "ce_probe.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user")
    ap.add_argument("--plan", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--model", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.action == "upload":
        upload(a.user, a.plan, a.model)
    elif a.action == "run":
        run(a.user, a.resume)
    elif a.action == "status":
        sh(KAGGLE, "kernels", "status", f"{a.user}/{KERNEL}")
    else:
        fetch(a.user)


if __name__ == "__main__":
    main()
