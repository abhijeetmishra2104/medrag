"""Score (query, passage) pairs with the MedCPT cross-encoder on a free Kaggle GPU, for hard-negative mining.

For each kept training query: its own passage and its first-stage candidates. The scores decide which
candidates are too close to the answer to be used as negatives (false-negative control).

    uv run python scripts/kaggle_ce_score.py upload <kaggle-user> [--job full]
    uv run python scripts/kaggle_ce_score.py run <kaggle-user> [--resume] [--fp32]
    uv run python scripts/kaggle_ce_score.py status <kaggle-user>
    uv run python scripts/kaggle_ce_score.py fetch <kaggle-user> [--job full]

Inputs written by ``upload``: ``pairs.parquet`` (qid, query, point ids: the positive first) and
``texts.parquet`` (point id, title + text, as the reranker reads it). Output: ``scores-NNNNN.parquet``
shards (qid, point ids, scores), resumable like the other Kaggle jobs.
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
DATASET = "medrag-ce-pairs"
KERNEL = "medrag-ce-score"
STAGE = ROOT / "data" / "kaggle"

KERNEL_SCRIPT = r"""
import glob, json, os, shutil, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import CrossEncoder

src = os.path.dirname(glob.glob("/kaggle/input/**/pairs.parquet", recursive=True)[0])
out = "/kaggle/working/scores"
os.makedirs(out, exist_ok=True)
for f in glob.glob("/kaggle/input/**/scores/scores-*.parquet", recursive=True):  # resume
    if not os.path.exists(os.path.join(out, os.path.basename(f))):
        shutil.copy2(f, out)
t = pq.read_table(f"{src}/texts.parquet")
texts = dict(zip(t.column("point_id").to_pylist(), t.column("text").to_pylist()))
pairs = pq.read_table(f"{src}/pairs.parquet").to_pylist()
ce = CrossEncoder("ncbi/MedCPT-Cross-Encoder", device="cuda", max_length=512,
                  activation_fn=torch.nn.Identity())
if HALF:
    ce.model.half()
print("gpu", torch.cuda.get_device_name(0), len(pairs), "queries", len(texts), "texts", HALF, flush=True)
SHARD, t_start, report = 2000, time.time(), []
for si in range(0, len(pairs), SHARD):
    path = f"{out}/scores-{si // SHARD:05d}.parquet"
    if os.path.exists(path):
        continue
    if time.time() - t_start > BUDGET:
        print("time budget reached", flush=True)
        break
    t0 = time.time()
    part = pairs[si : si + SHARD]
    flat = [(r["query"], texts[p]) for r in part for p in r["point_ids"]]
    order = np.argsort([len(p) for _, p in flat], kind="stable")
    raw = ce.predict([flat[i] for i in order], batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    scores = np.empty(len(flat), dtype=np.float32)
    scores[order] = np.asarray(raw, dtype=np.float32).reshape(-1)
    rows, k = [], 0
    for r in part:
        n = len(r["point_ids"])
        rows.append({"qid": r["qid"], "point_ids": r["point_ids"], "scores": scores[k : k + n].tolist()})
        k += n
    pq.write_table(pa.Table.from_pylist(rows), path + ".tmp")
    os.replace(path + ".tmp", path)
    secs = time.time() - t0
    report.append({"shard": si // SHARD, "pairs": len(flat), "seconds": round(secs, 1)})
    print(f"shard {si // SHARD}: {len(flat)} pairs in {secs:.0f} s ({len(flat) / secs:.0f}/s)", flush=True)
json.dump({"gpu": torch.cuda.get_device_name(0), "half": HALF, "shards": report,
           "seconds": round(time.time() - t_start, 1)}, open("/kaggle/working/report.json", "w"))
"""


def sh(*args: str) -> None:
    print("$", " ".join(args), file=sys.stderr)
    subprocess.run(args, check=True, text=True)


def upload(user: str, job: str) -> None:
    src = ROOT / "data" / "trainset" / job / "ce_input"
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for name in ("pairs.parquet", "texts.parquet"):
        shutil.copy2(src / name, stage / name)
    meta = {
        "title": "medrag ce pairs",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Synthetic queries and candidate PubMed chunks for cross-encoder scoring (private "
        "working data). Source: U.S. National Library of Medicine.",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    status = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if status.returncode == 0 and "ready" in status.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", job)
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))


def run(user: str, resume: bool, half: bool) -> None:
    stage = STAGE / KERNEL
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    (stage / "score.py").write_text(f"HALF = {half!r}\nBUDGET = {11 * 3600}\n{KERNEL_SCRIPT}")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "score.py",
        "language": "python",
        "kernel_type": "script",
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


def fetch(user: str, job: str) -> None:
    tmp = STAGE / "ce_output"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sh(KAGGLE, "kernels", "output", f"{user}/{KERNEL}", "-p", str(tmp), "-o")
    target = ROOT / "data" / "trainset" / job / "ce_scores"
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted((tmp / "scores").glob("scores-*.parquet")):
        shutil.copy2(f, target / f.name)
        n += 1
    if (tmp / "report.json").exists():
        shutil.copy2(tmp / "report.json", target / "report.json")
        print((tmp / "report.json").read_text())
    print(f"{n} score shards -> {target}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user")
    ap.add_argument("--job", default="full")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="full precision (slower)")
    a = ap.parse_args()
    if a.action == "upload":
        upload(a.user, a.job)
    elif a.action == "run":
        run(a.user, a.resume, not a.fp32)
    elif a.action == "status":
        sh(KAGGLE, "kernels", "status", f"{a.user}/{KERNEL}")
    else:
        fetch(a.user, a.job)


if __name__ == "__main__":
    main()
