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
import re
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


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(user: str, out: Path, attempts: int = 5) -> None:
    """Download the vectors one file at a time; files already here with the right SHA-256 are kept.

    Kaggle's output download can drop on a slow line, so each file is fetched on its own and retried.
    """
    tmp = STAGE / "output"
    src = tmp / "vectors"
    src.mkdir(parents=True, exist_ok=True)
    ref = f"{user}/{KERNEL}"

    def get(pattern: str) -> None:
        for i in range(attempts):
            r = subprocess.run(
                [
                    KAGGLE,
                    "kernels",
                    "output",
                    ref,
                    "-p",
                    str(tmp),
                    "-q",
                    "-o",
                    "--file-pattern",
                    pattern,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                return
            print(f"  retry {i + 1} for {pattern}: {r.stderr.strip()[-200:]}", file=sys.stderr)
        raise SystemExit(f"could not download {pattern}")

    get(r"manifest\.json$")
    manifest = json.loads((src / "manifest.json").read_text())
    for o in manifest["outputs"]:
        name = o["path"]
        path = src / name
        if path.exists() and _sha256(path) == o["sha256"]:
            continue
        print(f"downloading {name}", file=sys.stderr)
        get(re.escape(name) + "$")
        if _sha256(path) != o["sha256"]:
            raise SystemExit(f"{name}: SHA-256 does not match the manifest")
    if not manifest["complete"]:
        print(f"warning: only {manifest['vectors']:,} of {manifest['chunks_total']:,} chunks done")
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(out))
    print(f"{manifest['vectors']:,} vectors ({manifest['model']}) in {out}, all SHA-256 checked")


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
