"""Fine-tune a cross-encoder reranker on the training pairs, and score rerankers on the golden questions.

Same plan / worker / resume scheme as :mod:`medrag.finetune.embedder`. Each training row gives a query,
its positive passage and up to 10 hard negatives, each with the MedCPT cross-encoder's logit (the
teacher). Losses:

- ``bce``: pointwise, label 1 for the positive and 0 for each negative (binary cross-entropy);
- ``mse_distill``: pointwise distillation, regress the teacher's logit for every pair;
- ``listnet_distill``: listwise distillation, match the softmax over the teacher's logits per query;
- ``mnrl``: listwise with labels only, softmax cross-entropy with the positive as the right answer.

Scoring (``scores`` in ``metrics.json``):

- ``golden_dev_rerank``: each golden dev question's first-stage top 30 chunks (the default hybrid search),
  re-ordered by the model, paper-level metrics with the project's relevance labels;
- ``validation``: each synthetic validation query's positive and hard negatives, re-ordered by the model.

    python -m medrag.finetune.reranker --plan plan.json --trainset DIR --chunks DIR --golden FILE --out DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from medrag.finetune.data import EvalSet, chunk_texts, fill_texts, load_rows
from medrag.finetune.embedder import _device, _free, _gpu_name
from medrag.finetune.evaluate import score as score_rankings


@dataclass
class RerankConfig:
    name: str
    base_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    train: bool = True  # false: score the model as it is
    loss: str = "mse_distill"  # bce | mse_distill | listnet_distill | mnrl
    negatives: int = 7  # hard negatives per query
    batch_size: int = 32  # rows (pointwise: pairs; listwise: queries)
    lr: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    epochs: float = 1.0
    max_length: int = 512
    train_rows: int | None = None
    evals_per_epoch: int = 4
    patience: int = 2
    seed: int = 42

    @classmethod
    def from_dict(cls, d: dict) -> RerankConfig:
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown run settings: {sorted(unknown)}")
        return cls(**d)


def validation_rerank_set(rows: list[dict], negatives: int = 10) -> EvalSet:
    """Synthetic validation: the positive and the hard negatives of each query, to be re-ordered."""
    pool: dict[str, list[int]] = {}
    es = EvalSet("validation_rerank", {}, pool=pool)
    for r in rows:
        negs = r["negative_point_ids"][:negatives]
        es.queries[r["qid"]] = r["query"]
        pool[r["qid"]] = [*negs, r["positive_point_id"]]  # positive last: ties never favour it
        es.grades[r["qid"]] = {r["pmid"]: 2}
        for p in pool[r["qid"]]:
            es.pmid_of[p] = p // 1000
    return es


def rerank_scores(es: EvalSet, predict, batch_size: int = 64) -> dict:
    """Re-order each query's pool by ``predict(pairs)`` and score at the paper level; also time it."""
    from medrag.eval.metrics import dedupe

    t0 = time.perf_counter()
    ranked: dict[str, list[int]] = {}
    for q, pool in es.pool.items():  # type: ignore[union-attr]
        s = np.asarray(predict([(es.queries[q], es.corpus[p]) for p in pool]), dtype=np.float32)
        order = [pool[i] for i in np.argsort(-s.reshape(-1), kind="stable")]
        ranked[q] = [int(x) for x in dedupe(es.pmid_of[p] for p in order)]
    out: dict[str, Any] = score_rankings(es, ranked)
    out["pairs"] = int(np.sum([len(v) for v in (es.pool or {}).values()]))
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def first_stage_scores(es: EvalSet) -> dict:
    from medrag.eval.metrics import dedupe

    ranked = {
        q: [int(x) for x in dedupe(es.pmid_of[p] for p in pool)]
        for q, pool in es.pool.items()  # type: ignore[union-attr]
    }
    return score_rankings(es, ranked)


def _load(cfg: RerankConfig, path: str, device: str):
    import torch
    from sentence_transformers.cross_encoder import CrossEncoder

    model = CrossEncoder(path, device=device, max_length=cfg.max_length)
    model.model.config.num_labels = 1
    if not cfg.train:
        model.activation_fn = torch.nn.Identity()  # raw logits: sigmoid saturates and ties at 1.0
    return model


def _predictor(model, device: str):
    import torch

    def predict(pairs):
        return model.predict(
            pairs,
            batch_size=64,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
            convert_to_numpy=True,
        )

    if device == "cuda":
        model.model.half()
    return predict


def _datasets(cfg: RerankConfig, rows: list[dict], texts: dict[int, str]):
    from datasets import Dataset

    k = cfg.negatives
    if cfg.loss in ("bce", "mse_distill"):
        q, p, y = [], [], []
        for r in rows:
            items = [(r["positive_point_id"], 1.0, r["positive_score"])]
            items += [
                (n, 0.0, s)
                for n, s in zip(r["negative_point_ids"][:k], r["negative_scores"][:k], strict=True)
            ]
            for pid, label, teacher in items:
                q.append(r["query"])
                p.append(texts[pid])
                y.append(label if cfg.loss == "bce" else float(teacher))
        return Dataset.from_dict({"query": q, "passage": p, "label": y})
    if cfg.loss == "listnet_distill":
        q, docs, labels = [], [], []
        for r in rows:
            ids = [r["positive_point_id"], *r["negative_point_ids"][:k]]
            q.append(r["query"])
            docs.append([texts[i] for i in ids])
            labels.append([float(r["positive_score"]), *map(float, r["negative_scores"][:k])])
        return Dataset.from_dict({"query": q, "docs": docs, "labels": labels})
    if cfg.loss == "mnrl":
        cols: dict[str, list[str]] = {"query": [], "positive": []}
        for i in range(k):
            cols[f"negative_{i + 1}"] = []
        for r in rows:
            negs = r["negative_point_ids"][:k]
            if len(negs) < k:
                continue
            cols["query"].append(r["query"])
            cols["positive"].append(texts[r["positive_point_id"]])
            for i, n in enumerate(negs):
                cols[f"negative_{i + 1}"].append(texts[n])
        return Dataset.from_dict(cols)
    raise ValueError(f"unknown loss {cfg.loss}")


def _train(cfg: RerankConfig, args, sets: dict[str, EvalSet], run_dir: Path, device: str):
    import torch
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder import losses as L
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from transformers import EarlyStoppingCallback

    rows = load_rows(
        Path(args.trainset) / "train_ids.parquet",
        cfg.train_rows,
        cfg.seed,
        extra=["negative_scores", "positive_score"],
    )
    need = {r["positive_point_id"] for r in rows}
    for r in rows:
        need.update(r["negative_point_ids"][: cfg.negatives])
    texts = chunk_texts(args.chunks, need)
    train_ds = _datasets(cfg, rows, texts)
    del texts

    model = CrossEncoder(cfg.base_model, num_labels=1, max_length=cfg.max_length, device=device)
    loss = {
        "bce": lambda: L.BinaryCrossEntropyLoss(
            model, pos_weight=torch.tensor(float(cfg.negatives))
        ),
        "mse_distill": lambda: L.MSELoss(model),
        "listnet_distill": lambda: L.ListNetLoss(model),
        "mnrl": lambda: L.MultipleNegativesRankingLoss(model, num_negatives=cfg.negatives),
    }[cfg.loss]()

    gold = sets["golden_dev_rerank"]
    samples: list[dict[str, Any]] = []
    for q, pool in gold.pool.items():  # type: ignore[union-attr]
        rel = {pm for pm, g in gold.grades[q].items() if g >= 1}
        pos = [gold.corpus[p] for p in pool if gold.pmid_of[p] in rel]
        neg = [gold.corpus[p] for p in pool if gold.pmid_of[p] not in rel]
        if pos and neg:
            samples.append({"query": gold.queries[q], "positive": pos, "negative": neg})
    evaluator = CrossEncoderRerankingEvaluator(
        samples, at_k=10, always_rerank_positives=False, name="golden_dev", write_csv=False
    )

    steps = int(len(train_ds) // cfg.batch_size * cfg.epochs)
    eval_steps = max(20, steps // max(1, int(cfg.evals_per_epoch * cfg.epochs)))
    started = time.time()
    targs = CrossEncoderTrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        warmup_steps=int(steps * cfg.warmup_ratio),
        weight_decay=cfg.weight_decay,
        fp16=device == "cuda",
        use_cpu=device == "cpu",
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_golden_dev_ndcg@10",
        greater_is_better=True,
        logging_steps=max(5, eval_steps // 5),
        seed=cfg.seed,
        data_seed=cfg.seed,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        loss=loss,
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience)],
    )
    resume = any((run_dir / "checkpoints").glob("checkpoint-*"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if resume else None)
    info = {
        "train_rows": len(rows),
        "train_examples": len(train_ds),
        "planned_steps": steps,
        "steps_done": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric_value": trainer.state.best_metric,
        "train_seconds": round(time.time() - started, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if device == "cuda"
        else None,
        "log_history": trainer.state.log_history,
    }
    model.save_pretrained(str(run_dir / "model"))
    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    return model, info


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--trainset", required=True)
    p.add_argument("--chunks", required=True)
    p.add_argument("--golden", required=True, help="rerank set from `medrag finetune rerank-set`")
    p.add_argument("--out", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--time-budget", type=float, default=0.0)
    p.add_argument("--only", nargs="*")
    p.add_argument("--val-rows", type=int, default=1000)
    p.add_argument("--golden-questions", type=int, default=None)
    args = p.parse_args(argv)
    t0 = time.time()
    plan = [RerankConfig.from_dict(d) for d in json.loads(Path(args.plan).read_text())["runs"]]
    mine = [c for i, c in enumerate(plan) if i % args.workers == args.worker]
    if args.only:
        mine = [c for c in mine if c.name in args.only]
    device = _device()
    val_rows = load_rows(Path(args.trainset) / "validation_ids.parquet", args.val_rows)
    sets = {
        "golden_dev_rerank": EvalSet.load(args.golden, args.chunks, args.golden_questions),
        "validation": fill_texts(validation_rerank_set(val_rows), args.chunks),
    }
    print(f"worker {args.worker}/{args.workers} on {device}: {[c.name for c in mine]}", flush=True)
    for cfg in mine:
        run_dir = Path(args.out) / cfg.name
        if (run_dir / "metrics.json").exists():
            continue
        if args.time_budget and time.time() - t0 > args.time_budget:
            print("time budget reached", flush=True)
            break
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            start = time.time()
            info: dict = {}
            if cfg.train:
                model, info = _train(cfg, args, sets, run_dir, device)
            else:
                model = _load(cfg, cfg.base_model, device)
            predict = _predictor(model, device)
            scores = {name: rerank_scores(es, predict) for name, es in sets.items()}
            scores["golden_dev_first_stage"] = first_stage_scores(sets["golden_dev_rerank"])
            out = {
                "config": asdict(cfg),
                "device": device,
                "gpu": _gpu_name(),
                "seconds": round(time.time() - start, 1),
                **info,
                "scores": scores,
            }
            (run_dir / "metrics.json").write_text(json.dumps(out, indent=1))
            g = scores["golden_dev_rerank"]
            print(
                f"{cfg.name}: golden dev rerank nDCG@10 {g['ndcg@10']:.4f} recall@10 "
                f"{g['recall@10']:.4f}, val MRR@10 {scores['validation']['mrr@10']:.4f}",
                flush=True,
            )
        except Exception as e:  # one failed run must not stop the others
            import traceback

            traceback.print_exc()
            (run_dir / "error.txt").write_text(f"{type(e).__name__}: {e}")
        finally:
            _free()


if __name__ == "__main__":
    main()
