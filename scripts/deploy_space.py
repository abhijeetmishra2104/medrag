"""Deploy the demo to a Hugging Face Space in one command.

    uv run python scripts/deploy_space.py all --kind zerogpu   # free: Gradio on ZeroGPU (default)
    uv run python scripts/deploy_space.py all --kind docker    # Docker, CPU basic (paid plan to create)

Steps: ``index`` (index files -> private HF dataset), ``space`` (create or update the Space: files,
secrets, variables), ``wait`` (wait for it to run; time a cold start and one question), ``all`` (all three).

Hugging Face's Spaces docs (read 2026-12-23) ask for a paid plan to *create* a Docker or Gradio Space on
CPU; free accounts (verified email, older than 30 days) can host up to 2 Gradio Spaces on ZeroGPU. So
``zerogpu`` is the default: the index is held in memory (chunk, vector and BM25 files are uploaded, about
0.8 GB) and only the reranker uses the lent GPU. ``docker`` uploads a Qdrant snapshot instead and runs Qdrant
in the container.

Needs a Hugging Face token with write access in ``HF_TOKEN`` (.env). The Space reads the private index with
``HF_SPACE_READ_TOKEN`` if set (a read-only token is safer), else with ``HF_TOKEN``. The language-model keys
(GROQ_API_KEY, NVIDIA_API_KEY, GEMINI_API_KEY) are copied from the environment into the Space's secrets;
they never go into a file or a commit. For ``index --kind docker`` the local Qdrant
(``index.qdrant_url``) must be running.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medrag.config import load_settings  # noqa: E402

SPACE_NAME = "medrag"
DATA_NAME = "medrag-demo-index"
SECRETS = ["GROQ_API_KEY", "NVIDIA_API_KEY", "GEMINI_API_KEY"]
GITHUB_REPO = "abhijeetmishra2104/medrag"


def api():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set (put a write token in .env)")
    hf = HfApi(token=token)
    user = hf.whoami()["name"]
    return hf, user


def index(args: argparse.Namespace) -> None:
    if args.kind == "zerogpu":
        return index_files(args)
    return index_snapshot(args)


def index_files(args: argparse.Namespace) -> None:
    """Chunk, vector and BM25 files to a private dataset, laid out as ``medrag.serve.space`` reads them."""
    from medrag.index.embed import model_slug

    hf, user = api()
    s = load_settings()
    repo = f"{user}/{DATA_NAME}"
    hf.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    slug = model_slug(s.index.embed_model)
    sp = s.retrieval.sparse
    parts = [
        (s.index.chunks_dir, "chunks"),
        (s.index.vectors_dir / slug, f"vectors/{slug}"),
        (sp.index_dir / sp.variant, f"bm25/{sp.variant}"),
    ]
    for src, dest in parts:
        print(f"uploading {src} -> {repo}/{dest} ...")
        t = time.perf_counter()
        hf.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=str(src),
            path_in_repo=dest,
            allow_patterns=["*.parquet", "*.json", "*.npy", "*.npz", "*.pkl", "*.bin", "*.txt"],
            commit_message=f"{dest} at {_commit()}",
        )
        print(f"  {time.perf_counter() - t:.0f} s")
    manifest = {
        "kind": "files",
        "embed_model": s.index.embed_model,
        "bm25_variant": sp.variant,
        "commit": _commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    hf.upload_file(
        path_or_fileobj=json.dumps(manifest, indent=1).encode(),
        path_in_repo="manifest.json",
        repo_id=repo,
        repo_type="dataset",
        commit_message="manifest",
    )
    print("done")


def index_snapshot(args: argparse.Namespace) -> None:
    """Snapshot the configured collection and upload it with the BM25 files to a private dataset."""
    hf, user = api()
    s = load_settings()
    repo = f"{user}/{DATA_NAME}"
    hf.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="medrag-space-"))
    url = s.index.qdrant_url.rstrip("/")
    coll = s.index.collection
    print(f"snapshot of {coll} at {url} ...")
    t = time.perf_counter()
    name = httpx.post(f"{url}/collections/{coll}/snapshots", timeout=3600).json()["result"]["name"]
    snap = work / "index.snapshot"
    with httpx.stream("GET", f"{url}/collections/{coll}/snapshots/{name}", timeout=3600) as r:
        r.raise_for_status()
        with snap.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    httpx.delete(f"{url}/collections/{coll}/snapshots/{name}", timeout=600)
    print(f"  {snap.stat().st_size / 1e9:.2f} GB in {time.perf_counter() - t:.0f} s")
    sp = s.retrieval.sparse
    bm25 = sp.index_dir / sp.variant
    stage = work / "stage"
    (stage / "bm25").mkdir(parents=True)
    shutil.move(str(snap), stage / "index.snapshot")
    shutil.copytree(bm25, stage / "bm25" / sp.variant)
    manifest = {
        "collection": coll,
        "embed_model": s.index.embed_model,
        "bm25_variant": sp.variant,
        "commit": _commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"uploading to {repo} (private) ...")
    hf.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(stage),
        commit_message=f"index {coll} at {manifest['commit']}",
    )
    shutil.rmtree(work, ignore_errors=True)
    print("done")


def _full_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    sha = out.stdout.strip()
    pushed = subprocess.run(
        ["git", "branch", "-r", "--contains", sha], cwd=ROOT, capture_output=True, text=True
    )
    if not pushed.stdout.strip():
        sys.exit(
            f"commit {sha[:12]} is not on GitHub yet: push it first (the Space installs it from there)"
        )
    return sha


def _commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()[:12] or "unknown"


def space(args: argparse.Namespace) -> None:
    """Create or update the Space: its files (from git, so only committed code ships) and settings."""
    hf, user = api()
    s = load_settings()
    repo = f"{user}/{SPACE_NAME}"
    commit = _commit()
    if args.kind == "zerogpu":
        hf.create_repo(
            repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g",
            private=False, exist_ok=True,
        )  # fmt: skip
    else:
        hf.create_repo(repo, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    read_token = os.environ.get("HF_SPACE_READ_TOKEN") or os.environ["HF_TOKEN"]
    hf.add_space_secret(repo, "HF_TOKEN", read_token)
    for key in SECRETS:
        if os.environ.get(key):
            hf.add_space_secret(repo, key, os.environ[key])
        else:
            print(f"  {key} not set: that provider is left out on the Space")
    variables = {
        "MEDRAG_DATA_REPO": f"{user}/{DATA_NAME}",
        "MEDRAG_COMMIT": commit,
        "MEDRAG_INDEX__COLLECTION": s.index.collection,
    }
    for k, v in variables.items():
        hf.add_space_variable(repo, k, v)
    stage = Path(tempfile.mkdtemp(prefix="medrag-space-files-"))
    if args.kind == "zerogpu":
        # The package is installed from the public GitHub repository at this exact commit.
        subprocess.run(
            f"git archive HEAD deploy/zerogpu | tar -x -C {stage}", shell=True, cwd=ROOT, check=True
        )
        for name in ("app.py", "README.md"):
            shutil.copy(stage / "deploy" / "zerogpu" / name, stage / name)
        shutil.rmtree(stage / "deploy")
        (stage / "requirements.txt").write_text(
            f"medrag[serve] @ git+https://github.com/{GITHUB_REPO}@{_full_commit()}\n"
        )
    else:
        # Files as committed (git archive): nothing uncommitted or ignored can reach the Space.
        subprocess.run(
            f"git archive HEAD pyproject.toml uv.lock src configs deploy/space | tar -x -C {stage}",
            shell=True,
            cwd=ROOT,
            check=True,
        )
        shutil.copy(stage / "deploy" / "space" / "Dockerfile", stage / "Dockerfile")
        shutil.copy(stage / "deploy" / "space" / "README.md", stage / "README.md")
    hf.upload_folder(
        repo_id=repo,
        repo_type="space",
        folder_path=str(stage),
        commit_message=f"deploy {commit}",
        delete_patterns=["*"],
    )
    shutil.rmtree(stage, ignore_errors=True)
    print(f"https://huggingface.co/spaces/{repo}")


def wait(args: argparse.Namespace) -> None:
    """Wait for the build and start, then time the first question (cold start)."""
    hf, user = api()
    repo = f"{user}/{SPACE_NAME}"
    host = f"https://{user.lower()}-{SPACE_NAME}.hf.space"
    t0 = time.perf_counter()
    stage = ""
    while True:
        stage = hf.get_space_runtime(repo).stage
        print(f"  {time.perf_counter() - t0:5.0f} s  {stage}")
        if stage == "RUNNING":
            break
        if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            sys.exit(f"Space stopped at {stage}: see its logs on huggingface.co")
        time.sleep(15)
    t_run = time.perf_counter() - t0
    if args.kind == "zerogpu":
        return wait_gradio(repo, args.question, t0, t_run)
    while True:
        try:
            r = httpx.get(f"{host}/healthz", timeout=30)
            body = r.json()
        except (httpx.HTTPError, ValueError):
            body = {"status": "no answer"}
            r = None
        print(f"  {time.perf_counter() - t0:5.0f} s  /healthz {body.get('status')}")
        if r is not None and r.status_code == 200:
            break
        time.sleep(10)
    t_ready = time.perf_counter() - t0
    q = args.question
    t1 = time.perf_counter()
    r = httpx.post(f"{host}/ask", json={"question": q, "stream": False}, timeout=300)
    ans = r.json()
    t_ask = time.perf_counter() - t1
    print(
        json.dumps(
            {
                "running_after_s": round(t_run, 1),
                "ready_after_s": round(t_ready, 1),
                "service_startup_s": body.get("startup_s"),
                "first_question_s": round(t_ask, 1),
                "status": ans.get("status"),
                "citations": ans.get("citations"),
                "timings_ms": ans.get("timings_ms"),
                "versions": body.get("versions"),
            },
            indent=1,
        )
    )


def wait_gradio(repo: str, question: str, t0: float, t_run: float) -> None:
    """Time one question through the Gradio API (``uv run --with gradio_client ...``)."""
    try:
        from gradio_client import Client
    except ImportError:
        sys.exit("run with `uv run --with gradio_client python scripts/deploy_space.py wait`")
    client = Client(repo, verbose=False)
    t1 = time.perf_counter()
    job = client.submit(question, api_name="/ask")
    first = None
    for out in job:
        if first is None and out and out[0] and not out[0].startswith("*Reading"):
            first = time.perf_counter() - t1
    answer, sources, footer = job.outputs()[-1]
    print(
        json.dumps(
            {
                "running_after_s": round(t_run, 1),
                "ready_after_s": round(t1 - t0, 1),
                "first_text_s": None if first is None else round(first, 1),
                "first_question_s": round(time.perf_counter() - t1, 1),
                "answer": answer[:300],
                "cited": sources.count("✓ cited"),
                "footer": footer,
            },
            indent=1,
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["index", "space", "wait", "all"])
    p.add_argument("--kind", choices=["zerogpu", "docker"], default="zerogpu")
    p.add_argument(
        "--question",
        default="What do randomized trials show about vitamin D and fractures?",
        help="Question asked by `wait`.",
    )
    args = p.parse_args()
    steps = {"index": [index], "space": [space], "wait": [wait], "all": [index, space, wait]}
    for step in steps[args.step]:
        step(args)


if __name__ == "__main__":
    main()
