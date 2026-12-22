"""Score reranker candidates on a free Kaggle GPU (P100) instead of the 8 GB laptop.

The laptop cannot keep a 110M-parameter cross-encoder on its GPU next to everything else (it stalls under
memory pressure), so the heavy part of ``rerank_sweep.py score`` runs here. Same models, same inputs, same
settings as ``CrossEncoderReranker`` (raw logits, max length 512); latency is still measured on the laptop.

    uv run python scripts/kaggle_rerank.py upload <kaggle-user>   # questions + candidates -> private dataset
    uv run python scripts/kaggle_rerank.py run <kaggle-user>      # push and start the scoring script
    uv run python scripts/kaggle_rerank.py status <kaggle-user>
    uv run python scripts/kaggle_rerank.py fetch <kaggle-user>    # scores_<model>.npz -> artifacts/s07/
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
DATASET = "medrag-rerank-candidates"
KERNEL = "medrag-rerank-score"
STAGE = ROOT / "data" / "kaggle"
OUT = ROOT / "artifacts" / "s07"
MODELS = {
    "cross-encoder/ms-marco-MiniLM-L6-v2": "minilm",
    "ncbi/MedCPT-Cross-Encoder": "medcpt",
    "BAAI/bge-reranker-base": "bge",
}

KERNEL_SCRIPT = r"""
import glob, json, os, time
import numpy as np
import torch
from sentence_transformers import CrossEncoder

src = os.path.dirname(glob.glob("/kaggle/input/**/pairs.json", recursive=True)[0])
pairs = json.load(open(f"{src}/pairs.json"))
texts = {int(k): v for k, v in json.load(open(f"{src}/cand_texts.json")).items()}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("cuda", torch.cuda.is_available(), len(pairs), "questions", len(texts), "texts", flush=True)
report = {}
for model, short in MODELS.items():
    ce = CrossEncoder(model, device=DEVICE, max_length=512, activation_fn=torch.nn.Identity())
    t0, arrays, n = time.time(), {}, 0
    for qid, q in pairs.items():
        ids = q["ids"]
        passages = [texts[p] for p in ids]
        order = np.argsort([len(p) for p in passages], kind="stable")
        raw = ce.predict([(q["question"], passages[i]) for i in order], batch_size=64,
                         show_progress_bar=False, convert_to_numpy=True)
        out = np.empty(len(ids), dtype=np.float32)
        out[order] = np.asarray(raw, dtype=np.float32).reshape(-1)
        arrays[f"{qid}|ids"] = np.array(ids, dtype=np.int64)
        arrays[f"{qid}|scores"] = out
        n += len(ids)
    np.savez_compressed(f"/kaggle/working/scores_{short}.npz", **arrays)
    report[short] = {"pairs": n, "seconds": round(time.time() - t0, 1)}
    print(short, report[short], flush=True)
    del ce
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
json.dump({"gpu": gpu, "models": report}, open("/kaggle/working/report.json", "w"))
"""


def sh(*args: str) -> None:
    print("$", " ".join(args), file=sys.stderr)
    subprocess.run(args, check=True, text=True)


def upload(user: str) -> None:
    import rerank_sweep as rr

    from medrag.eval.golden import load_golden

    stages = rr.first_stages()
    items = load_golden(rr.rs.GOLDEN)
    need = {
        i.id: list(dict.fromkeys(stages["hybrid"][i.id] + stages["dense"][i.id])) for i in items
    }
    texts = rr.candidate_texts(need)
    stage = STAGE / DATASET
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    pairs = {i.id: {"question": i.question, "ids": need[i.id]} for i in items}
    (stage / "pairs.json").write_text(json.dumps(pairs))
    (stage / "cand_texts.json").write_text(json.dumps({str(k): v for k, v in texts.items()}))
    meta = {
        "title": "medrag rerank candidates",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Evaluation questions and candidate PubMed chunks for reranker scoring (private "
        "working data). Source: U.S. National Library of Medicine.",
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    status = subprocess.run(
        [KAGGLE, "datasets", "status", f"{user}/{DATASET}"], capture_output=True, text=True
    )
    if status.returncode == 0 and "ready" in status.stdout.lower():
        sh(KAGGLE, "datasets", "version", "-p", str(stage), "-m", "update")
    else:
        sh(KAGGLE, "datasets", "create", "-p", str(stage))  # private unless --public is passed


def run(user: str, cpu: bool = False) -> None:
    kernel = KERNEL + ("-cpu" if cpu else "")
    stage = STAGE / kernel
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    (stage / "score.py").write_text(f"MODELS = {MODELS!r}\n{KERNEL_SCRIPT}")
    meta = {
        "id": f"{user}/{kernel}",
        "title": kernel,
        "code_file": "score.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not cpu,
        **({} if cpu else {"machine_shape": "NvidiaTeslaP100"}),
        "enable_internet": True,  # downloads the models from Hugging Face
        "dataset_sources": [f"{user}/{DATASET}"],
        "kernel_sources": [],
        "competition_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sh(KAGGLE, "kernels", "push", "-p", str(stage))


def fetch(user: str, cpu: bool = False) -> None:
    tmp = STAGE / "rerank_output"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    kernel = KERNEL + ("-cpu" if cpu else "")
    sh(KAGGLE, "kernels", "output", f"{user}/{kernel}", "-p", str(tmp), "-o")
    report = json.loads((tmp / "report.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for short in report["models"]:
        name = f"scores_{short}.npz"
        target = OUT / name
        if short == "minilm" and target.exists():
            target = OUT / "scores_minilm.kaggle.npz"  # keep the laptop run; compare the two
        shutil.copy2(tmp / name, target)
        print(f"{name} -> {target}")
    (OUT / "kaggle_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["upload", "run", "status", "fetch"])
    ap.add_argument("user")
    ap.add_argument("--cpu", action="store_true", help="CPU-only kernel (no GPU queue)")
    a = ap.parse_args()
    if a.action == "upload":
        upload(a.user)
    elif a.action == "run":
        run(a.user, a.cpu)
    elif a.action == "status":
        sh(KAGGLE, "kernels", "status", f"{a.user}/{KERNEL}" + ("-cpu" if a.cpu else ""))
    else:
        fetch(a.user, a.cpu)


if __name__ == "__main__":
    main()
