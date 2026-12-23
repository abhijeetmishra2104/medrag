"""Fine-tune a sentence-transformers embedding model on the training pairs, and score it.

One plan file lists the runs (see :class:`RunConfig`); a worker takes every ``workers``-th run, so one
process per GPU covers the plan. Each run writes ``<out>/<name>/metrics.json`` (config, timings, training
curve, validation and golden-pool scores) and ``<out>/<name>/model/``; a run whose metrics file exists is
skipped, and a run with checkpoints resumes from the last one. Runs with ``train: false`` only score a model
as it is (the baseline, and MedCPT).

    python -m medrag.finetune.embedder --plan plan.json --trainset DIR --chunks DIR --golden FILE \\
        --out DIR [--worker 0 --workers 1] [--time-budget SECONDS]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from medrag.finetune.data import (
    EvalSet,
    chunk_texts,
    fill_texts,
    load_rows,
    training_columns,
    validation_set,
)
from medrag.finetune.evaluate import evaluate, medcpt, sentence_transformer

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class RunConfig:
    name: str
    base_model: str = "BAAI/bge-base-en-v1.5"
    train: bool = True  # false: score the model as it is
    encoder: str = "st"  # st | medcpt (score only)
    loss: str = "cached_mnrl"  # mnrl | cached_mnrl
    hard_negatives: int = 1  # 0 = in-batch negatives only
    batch_size: int = 128
    mini_batch_size: int = (
        32  # cached_mnrl: rows per forward pass (memory), not the batch the loss sees
    )
    scale: float = 20.0  # 1 / temperature of the softmax over similarities
    lr: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    epochs: float = 1.0
    max_seq_length: int = 512
    train_rows: int | None = None  # a fixed subset, for the learning curve
    evals_per_epoch: int = 5
    patience: int = 2  # stop after this many evaluations without a better validation score
    seed: int = 42
    query_prefix: str = BGE_PREFIX
    select_on: str = (
        "validation"  # validation | golden: which in-training score picks the checkpoint
    )

    @classmethod
    def from_dict(cls, d: dict) -> RunConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown run settings: {sorted(unknown)}")
        return cls(**d)


def _device() -> str:
    import torch

    if os.environ.get("MEDRAG_DEVICE"):
        return os.environ["MEDRAG_DEVICE"]

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _score(cfg: RunConfig, model, sets: dict[str, EvalSet], device: str) -> dict:
    if cfg.encoder == "medcpt":
        enc = medcpt(device)
    else:
        enc = sentence_transformer(model, cfg.query_prefix, name=cfg.name)
    return {name: evaluate(es, enc) for name, es in sets.items()}


def _train(cfg: RunConfig, args, sets: dict[str, EvalSet], run_dir: Path, device: str) -> tuple:
    import torch
    from datasets import Dataset
    from sentence_transformers import (  # type: ignore[attr-defined]
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.evaluation import InformationRetrievalEvaluator, SequentialEvaluator
    from sentence_transformers.training_args import BatchSamplers
    from transformers import EarlyStoppingCallback, TrainerCallback

    rows = load_rows(Path(args.trainset) / "train_ids.parquet", cfg.train_rows, cfg.seed)
    need = {r["positive_point_id"] for r in rows}
    for r in rows:
        need.update(r["negative_point_ids"][: cfg.hard_negatives])
    texts = chunk_texts(args.chunks, need)
    cols = training_columns(rows, texts, cfg.hard_negatives, cfg.query_prefix)
    del texts
    train_ds = Dataset.from_dict(cols)

    model = SentenceTransformer(cfg.base_model, device=device)
    model.max_seq_length = cfg.max_seq_length
    if cfg.loss == "cached_mnrl":
        loss = losses.CachedMultipleNegativesRankingLoss(
            model, scale=cfg.scale, mini_batch_size=cfg.mini_batch_size
        )
    elif cfg.loss == "mnrl":
        loss = losses.MultipleNegativesRankingLoss(model, scale=cfg.scale)
    else:
        raise ValueError(f"unknown loss {cfg.loss}")

    def ir(es: EvalSet, name: str):
        by_pmid: dict[int, list[int]] = {}
        for p, pm in es.pmid_of.items():
            by_pmid.setdefault(pm, []).append(p)
        rel = {
            q: {str(p) for pm, g in gr.items() if g >= 1 for p in by_pmid.get(pm, [])}
            for q, gr in es.grades.items()
        }
        return InformationRetrievalEvaluator(
            queries=es.queries,
            corpus={str(k): v for k, v in es.corpus.items()},  # golden: the union of all pools
            relevant_docs=rel,
            name=name,
            query_prompt=cfg.query_prefix,
            batch_size=128,
            ndcg_at_k=[10],
            mrr_at_k=[10],
            accuracy_at_k=[1, 10],
            precision_recall_at_k=[10, 20],
            map_at_k=[100],
            write_csv=False,
        )

    evaluator = SequentialEvaluator(
        [ir(sets["validation"], "val"), ir(sets["golden_dev_pool"], "golden_dev")]
    )
    if cfg.select_on not in ("validation", "golden"):
        raise ValueError(f"select_on must be validation or golden, not {cfg.select_on}")
    best_metric = (
        "eval_val_cosine_ndcg@10"
        if cfg.select_on == "validation"
        else "eval_golden_dev_cosine_ndcg@10"
    )

    steps = int(len(train_ds) // cfg.batch_size * cfg.epochs)
    eval_steps = max(20, steps // max(1, int(cfg.evals_per_epoch * cfg.epochs)))
    started = time.time()

    class Budget(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            if args.time_budget and time.time() - args.t0 > args.time_budget:
                control.should_training_stop = True
                control.should_save = True

    targs = SentenceTransformerTrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        warmup_steps=int(steps * cfg.warmup_ratio),
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="linear",
        fp16=device == "cuda",
        use_cpu=device == "cpu",
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=best_metric,
        greater_is_better=True,
        logging_steps=max(5, eval_steps // 5),
        seed=cfg.seed,
        data_seed=cfg.seed,
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        loss=loss,
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience), Budget()],
    )
    resume = any((run_dir / "checkpoints").glob("checkpoint-*"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if resume else None)
    info = {
        "train_rows": len(train_ds),
        "planned_steps": steps,
        "steps_done": trainer.state.global_step,
        "eval_steps": eval_steps,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": best_metric,
        "best_metric_value": trainer.state.best_metric,
        "train_seconds": round(time.time() - started, 1),
        "resumed": resume,
        "stopped_by_time_budget": bool(
            args.time_budget and time.time() - args.t0 > args.time_budget
        ),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if device == "cuda"
        else None,
        "log_history": trainer.state.log_history,
    }
    model.save_pretrained(str(run_dir / "model"))
    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    return model, info


def run_one(cfg: RunConfig, args, sets: dict[str, EvalSet], device: str) -> dict:
    from sentence_transformers import SentenceTransformer

    run_dir = Path(args.out) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info: dict = {}
    model = None
    if cfg.train:
        model, info = _train(cfg, args, sets, run_dir, device)
    elif cfg.encoder == "st":
        model = SentenceTransformer(cfg.base_model, device=device)
        model.max_seq_length = cfg.max_seq_length
    if model is not None and device == "cuda":
        model.half()  # scoring in fp16 for every model alike
    scores = _score(cfg, model, sets, device)
    out = {
        "config": asdict(cfg),
        "device": device,
        "gpu": _gpu_name(),
        "seconds": round(time.time() - t0, 1),
        **info,
        "scores": scores,
    }
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1))
    return out


def _gpu_name() -> str | None:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument(
        "--trainset", required=True, help="folder with train_ids.parquet, validation_ids.parquet"
    )
    p.add_argument("--chunks", required=True)
    p.add_argument("--golden", required=True, help="golden pool file from `medrag finetune pool`")
    p.add_argument("--out", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--time-budget", type=float, default=0.0, help="seconds; 0 = none")
    p.add_argument("--only", nargs="*", help="run only these names")
    p.add_argument(
        "--val-rows", type=int, default=None, help="smaller validation set (smoke tests)"
    )
    p.add_argument(
        "--golden-questions", type=int, default=None, help="first N questions (smoke tests)"
    )
    args = p.parse_args(argv)
    args.t0 = time.time()
    plan = [RunConfig.from_dict(d) for d in json.loads(Path(args.plan).read_text())["runs"]]
    mine = [c for i, c in enumerate(plan) if i % args.workers == args.worker]
    if args.only:
        mine = [c for c in mine if c.name in args.only]
    device = _device()
    val_rows = load_rows(Path(args.trainset) / "validation_ids.parquet", args.val_rows)
    sets = {
        "validation": fill_texts(validation_set(val_rows), args.chunks),
        "golden_dev_pool": EvalSet.load(args.golden, args.chunks, args.golden_questions),
    }
    print(
        f"worker {args.worker}/{args.workers} on {device}: runs {[c.name for c in mine]}",
        flush=True,
    )
    for cfg in mine:
        if (Path(args.out) / cfg.name / "metrics.json").exists():
            print(f"{cfg.name}: done already", flush=True)
            continue
        if args.time_budget and time.time() - args.t0 > args.time_budget:
            print("time budget reached", flush=True)
            break
        try:
            out = run_one(cfg, args, sets, device)
            g, v = out["scores"]["golden_dev_pool"], out["scores"]["validation"]
            print(
                f"{cfg.name}: val ndcg@10 {v['ndcg@10']:.4f}, golden dev pool ndcg@10 "
                f"{g['ndcg@10']:.4f} recall@20 {g['recall@20']:.4f} ({out['seconds']:.0f} s)",
                flush=True,
            )
        except Exception as e:  # one failed run must not stop the others
            import traceback

            traceback.print_exc()
            err = Path(args.out) / cfg.name / "error.txt"
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(f"{type(e).__name__}: {e}")
        finally:
            _free()


def _free() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
