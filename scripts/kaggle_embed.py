"""Run the embedding job on a free Kaggle GPU: upload chunks, push the notebook, fetch the vectors.

Needs the Kaggle CLI (a dev dependency) with ``KAGGLE_API_TOKEN`` set, and a phone-verified Kaggle
account (without it, Kaggle silently runs notebooks with no GPU and no internet).

    uv run python scripts/kaggle_embed.py upload <kaggle-user>   # chunks + package wheel -> private dataset
    uv run python scripts/kaggle_embed.py run <kaggle-user>      # push and start notebooks/embed_corpus.ipynb
    uv run python scripts/kaggle_embed.py status <kaggle-user>
    uv run python scripts/kaggle_embed.py fetch <kaggle-user>    # vectors -> data/vectors/<model>/

If a run times out, ``run <user> --resume`` attaches the previous run's output so finished shards are
copied instead of embedded again.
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
DATASET = "medrag-chunks"
KERNEL = "medrag-embed-corpus"
STAGE = ROOT / "data" / "kaggle"


def sh(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(args), file=sys.stderr)
    return subprocess.run(args, check=check, text=True, capture_output=False)


def upload(user: str, chunks: Path) -> None:
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    manifest = json.loads((chunks / "manifest.json").read_text())
    for o in manifest["outputs"]:
        shutil.copy2(chunks / o["path"], stage / o["path"])
    shutil.copy2(chunks / "manifest.json", stage / "manifest.json")
    sh("uv", "build", "--wheel", "--out-dir", str(stage))
    meta = {
        "title": "medrag chunks",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "PubMed title+abstract chunks for embedding (private working data). "
        "Source: U.S. National Library of Medicine.",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if exists.returncode == 0 and "ready" in exists.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", manifest["fingerprint"][:12])
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))  # private unless --public is passed


def run(user: str, resume: bool) -> None:
    stage = STAGE / KERNEL
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(ROOT / "notebooks" / "embed_corpus.ipynb", stage / "embed_corpus.ipynb")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "embed_corpus.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,  # downloads the model from Hugging Face
        "dataset_sources": [f"{user}/{DATASET}"],
        "kernel_sources": [f"{user}/{KERNEL}"] if resume else [],
        "competition_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sh(KAGGLE, "kernels", "push", "-p", str(stage))


def fetch(user: str, out: Path) -> None:
    tmp = STAGE / "output"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sh(KAGGLE, "kernels", "output", f"{user}/{KERNEL}", "-p", str(tmp))
    src = tmp / "vectors"
    manifest = json.loads((src / "manifest.json").read_text())
    if not manifest["complete"]:
        print(f"warning: only {manifest['vectors']:,} of {manifest['chunks_total']:,} chunks done")
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(out))
    print(f"{manifest['vectors']:,} vectors ({manifest['model']}) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user", help="your Kaggle username")
    ap.add_argument("--chunks", type=Path, default=ROOT / "data" / "chunks")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "vectors" / "bge-base-en-v1.5")
    ap.add_argument(
        "--resume", action="store_true", help="reuse the previous run's finished shards"
    )
    args = ap.parse_args()
    if args.action == "upload":
        upload(args.user, args.chunks)
    elif args.action == "run":
        run(args.user, args.resume)
    elif args.action == "status":
        sh(KAGGLE, "kernels", "status", f"{args.user}/{KERNEL}")
    else:
        fetch(args.user, args.out)


if __name__ == "__main__":
    main()
