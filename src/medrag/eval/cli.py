"""``medrag eval``: score a pipeline configuration, public benchmarks, and the human review tools."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from medrag.config import load_settings

app = typer.Typer(
    help="Evaluate the system: golden-set runs, public benchmarks, human review and judge agreement.",
    no_args_is_help=False,
    invoke_without_command=True,
)


def _command_line() -> str:
    args = " ".join(sys.argv[1:])
    return f"`uv run medrag {args}`"


from medrag.eval.gate import app as gate_app  # noqa: E402

app.add_typer(gate_app, name="gate")


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        str | None,
        typer.Option("--config", "-c", help="A file in configs/eval/ (name or path)."),
    ] = None,
    split: Annotated[
        str | None, typer.Option(help="dev | test | all (default: the config's).")
    ] = None,
    smoke: Annotated[bool, typer.Option(help="Only the small smoke subset.")] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    generate: Annotated[
        bool, typer.Option(help="Answer the questions (off: retrieval only).")
    ] = True,
    judge: Annotated[bool, typer.Option(help="Judge the answers.")] = True,
    record: Annotated[
        bool | None,
        typer.Option(help="Append to docs/RESULTS.md (default: yes, unless smoke/limit/partial)."),
    ] = None,
) -> None:
    """Score a configuration on the golden set: `medrag eval --config baseline_dense`."""
    if ctx.invoked_subcommand is not None:
        return
    if config is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)
    from medrag.eval import report
    from medrag.eval.results import append_row
    from medrag.eval.runner import EvalConfig, run

    cfg = EvalConfig.load(config)
    typer.echo(f"{cfg.name}: {cfg.description}")
    result = run(cfg, split=split, smoke=smoke, limit=limit, generate=generate, use_judge=judge)
    meta = json.loads((result.run_dir / "config.json").read_text())
    meta["run_dir"] = str(result.run_dir)
    summary = report.summarize(result.records)
    summary["complete"] = result.complete
    (result.run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (result.run_dir / "report.md").write_text(report.markdown(summary, result.records, meta))
    m = summary["metrics"]

    def show(key: str) -> str:
        v = m[key]
        return (
            "n/a"
            if v["n"] == 0
            else f"{v['mean']:.3f} [{v['low']:.3f}, {v['high']:.3f}] (n={v['n']})"
        )

    typer.echo(f"\nrun folder: {result.run_dir}")
    for key in (
        "recall@10",
        "ndcg@10",
        "mrr@10",
        "context_recall",
        "faithfulness",
        "citation_precision",
        "citation_recall",
        "correctness",
        "abstain_right",
        "refusal_right",
    ):
        typer.echo(f"  {key:20s} {show(key)}")
    typer.echo(f"  failures: {summary['failures']}")
    if not result.complete:
        typer.secho(
            "incomplete: some questions were not answered (daily quota?) or some judge calls "
            f"failed ({summary['judge_errors']}). Run the same command again later; cached "
            "answers and judgements cost nothing.",
            fg=typer.colors.YELLOW,
        )
    should_record = record if record is not None else (result.complete and not smoke and not limit)
    if should_record:  # retrieval-only runs get "n/a" in the answer columns
        row = append_row(
            "Retrieval and answer quality (own question set)",
            "R",
            report.results_cells(summary, meta, _command_line()),
        )
        typer.echo(f"recorded as {row} in docs/RESULTS.md")


@app.command()
def beir(
    datasets: Annotated[list[str], typer.Argument(help="nfcorpus, scifact, trec-covid")],
    root: Annotated[Path, typer.Option(help="Where the datasets are stored.")] = Path("data/beir"),
    device: Annotated[str | None, typer.Option(help="cpu | mps | cuda for encoding.")] = None,
    batch_size: int = 32,
    record: Annotated[bool, typer.Option(help="Append rows to docs/RESULTS.md.")] = True,
    retriever: Annotated[
        list[str] | None,
        typer.Option(help="dense, bm25, rrf, weighted (repeatable; default dense)."),
    ] = None,
) -> None:
    """Retrieval on BEIR benchmarks: dense (exact search), BM25 and hybrid, with the configured settings.

    BM25 and fusion settings come from ``retrieval`` in the config (chosen on our own dev split, never
    tuned on BEIR)."""
    from medrag.eval import beir as b
    from medrag.eval.results import append_row, fmt, git_commit
    from medrag.index.embed import Embedder, model_slug
    from medrag.index.hybrid import rrf, weighted
    from medrag.index.sparse import BM25Index, BM25Params, Doc

    settings = load_settings()
    s = settings.index
    sp, hy = settings.retrieval.sparse, settings.retrieval.hybrid
    kinds = retriever or ["dense"]
    unknown = set(kinds) - {"dense", "bm25", "rrf", "weighted"}
    if unknown:
        raise typer.BadParameter(f"unknown retriever(s) {sorted(unknown)}")
    encoder = Embedder(s.embed_model, device or s.device, s.query_prefix, s.max_tokens)
    labels = {
        "dense": f"{s.embed_model} (dense, exact)",
        "bm25": f"BM25 {sp.variant} (k1 {sp.k1}, b {sp.b})",
        "rrf": f"hybrid RRF c={hy.rrf_c:g}, depth {hy.dense_depth}/{hy.sparse_depth} "
        f"(bge-base + BM25 {sp.variant} k1 {sp.k1} b {sp.b})",
        "weighted": f"hybrid weighted alpha={hy.alpha:g}, depth {hy.dense_depth}/{hy.sparse_depth} "
        f"(bge-base + BM25 {sp.variant} k1 {sp.k1} b {sp.b})",
    }
    for name in datasets:
        if name not in b.DATASETS:
            raise typer.BadParameter(f"unknown dataset {name!r}; choose from {b.DATASETS}")
        folder = b.download(name, root)
        data = b.load(folder)
        typer.echo(f"{name}: {len(data.doc_ids):,} documents, {len(data.queries)} test queries")
        need_dense = bool({"dense", "rrf", "weighted"} & set(kinds))
        need_bm25 = bool({"bm25", "rrf", "weighted"} & set(kinds))
        depth = max(100, hy.dense_depth, hy.sparse_depth)
        dense = sparse = None
        if need_dense:
            cache = root / "vectors" / model_slug(s.embed_model) / f"{name}.npy"
            vecs = b.doc_vectors(data, encoder, cache, batch_size)
            dense = b.dense_hits(data, encoder, vecs, depth)
        if need_bm25:
            t0 = time.perf_counter()
            index = BM25Index.build((Doc(i, t) for i, t in enumerate(data.doc_texts)), sp.variant)
            typer.echo(
                f"  BM25 index: {len(index.vocab):,} terms, {time.perf_counter() - t0:.1f} s"
            )
            sparse = b.bm25_hits(data, index, BM25Params(sp.k1, sp.b), depth)
        for kind in kinds:
            if kind == "dense":
                ranked = {q: [i for i, _ in h] for q, h in dense.items()}  # type: ignore[union-attr]
            elif kind == "bm25":
                ranked = {q: [i for i, _ in h] for q, h in sparse.items()}  # type: ignore[union-attr]
            else:
                ranked = {}
                for q in data.queries:
                    d = dense[q][: hy.dense_depth]  # type: ignore[index]
                    sh = sparse[q][: hy.sparse_depth]  # type: ignore[index]
                    fused = rrf([d, sh], hy.rrf_c) if kind == "rrf" else weighted(d, sh, hy.alpha)
                    ranked[q] = [i for i, _ in fused]
            scores = b.score_rankings(data, ranked)
            out = Path("artifacts/eval/beir") / model_slug(s.embed_model) / f"{name}_{kind}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"label": labels[kind], **scores}, indent=2))
            typer.echo(
                f"  {kind:8s} nDCG@10 {scores['ndcg@10']:.4f}  recall@10 {scores['recall@10']:.4f}  "
                f"recall@100 {scores['recall@100']:.4f}  MRR@10 {scores['mrr@10']:.4f}"
            )
            if not record:
                continue
            row = append_row(
                "Public benchmarks (retriever only)",
                "B",
                [
                    labels[kind],
                    name,
                    str(int(scores["queries"])),
                    f"{int(scores['docs']):,}",
                    fmt(scores["ndcg@10"]),
                    fmt(scores["recall@10"]),
                    fmt(scores["recall@100"]),
                    fmt(scores["mrr@10"]),
                    git_commit(),
                    _command_line(),
                ],
            )
            typer.echo(f"  recorded as {row} in docs/RESULTS.md")


@app.command()
def pubmedqa(
    sample: Annotated[
        int, typer.Option(help="Questions sampled from the 500-question test split.")
    ] = 100,
    seed: int = 0,
    provider: Annotated[
        str | None, typer.Option(help="Answering provider (default: configured).")
    ] = None,
    root: Path = Path("data/pubmedqa"),
    record: Annotated[
        bool, typer.Option(help="Append a row to docs/RESULTS.md when complete.")
    ] = True,
) -> None:
    """PubMedQA yes/no/maybe accuracy of the answering model (reasoning-required setting)."""
    from medrag.eval import pubmedqa as pq
    from medrag.eval.results import append_row, fmt, git_commit
    from medrag.eval.stats import bootstrap_ci
    from medrag.llm import build_client

    settings = load_settings()
    llm = build_client(settings, provider, with_fallback=False)
    pq.download(root)
    items = pq.load_test(root, sample, seed)
    typer.echo(f"PubMedQA: {len(items)} test questions, answered by {llm.name}")
    records = pq.answer_all(items, llm)
    scores = pq.score(records)
    ci = bootstrap_ci(scores["accuracy_values"])
    out = Path("artifacts/eval/pubmedqa") / f"{llm.name.replace('/', '_')}_n{sample}_s{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scores": scores, "records": records}, indent=2))
    typer.echo(
        f"  accuracy {ci} (n={scores['n']}), macro-F1 {scores['macro_f1']:.3f}, "
        f"predicted {scores['predicted']}, gold {scores['gold']}, skipped {scores['skipped']}"
    )
    if scores["skipped"]:
        typer.secho(
            "incomplete (daily limit): run again later; answers so far are cached.",
            fg=typer.colors.YELLOW,
        )
    elif record:
        row = append_row(
            "PubMedQA (answer accuracy)",
            "P",
            [
                llm.name,
                "reasoning required, prompt pubmedqa_v1, temperature 0",
                f"{scores['n']} of 500 (seed {seed})",
                str(ci),
                fmt(scores["macro_f1"]),
                f"{scores['invalid']}",
                git_commit(),
                _command_line(),
            ],
        )
        typer.echo(f"  recorded as {row} in docs/RESULTS.md")


def _key(prompt: str, choices: str) -> str:
    """Read one key press from ``choices`` (case-insensitive)."""
    import click

    while True:
        typer.echo(prompt, nl=False)
        ch = click.getchar().lower()
        typer.echo(ch)
        if ch in choices:
            return ch


def _wrap(text: str, indent: str = "    ") -> str:
    import textwrap

    return "\n".join(
        textwrap.fill(p, 100, initial_indent=indent, subsequent_indent=indent)
        for p in text.splitlines()
        if p.strip()
    )


@app.command()
def review(
    golden: Path = Path("eval/golden/golden_v1.jsonl"),
    qrels: Path = Path("eval/golden/qrels_v1.jsonl"),
    corpus: Path = Path("data/corpus"),
    again: Annotated[bool, typer.Option(help="Also show questions reviewed before.")] = False,
    only: Annotated[str | None, typer.Option(help="Only this question type.")] = None,
    flagged: Annotated[
        bool,
        typer.Option(help="Only questions the screening changed, flagged or proposed to reject."),
    ] = False,
    split: Annotated[str | None, typer.Option(help="Only this split (dev or test).")] = None,
) -> None:
    """Review the golden questions one by one: approve, edit, reject or skip. Saved after each one."""
    from datetime import date

    from medrag.eval.draft import fetch_docs
    from medrag.eval.golden import NEEDS_HUMAN, load_golden, load_qrels, replace_item

    items = load_golden(golden, include_rejected=True)
    grades = load_qrels(qrels)
    todo = [
        i
        for i in items
        if (again or i.review.status == "unreviewed")
        and (only is None or i.qtype == only)
        and (split is None or i.split == split)
        and (not flagged or (i.review.screen in NEEDS_HUMAN and not i.review.second))
    ]
    # Proposed rejections first, then flags, then edits: the decisions that matter most come early.
    order = {"reject": 0, "flag": 1, "edit": 2}
    todo.sort(key=lambda i: order.get(i.review.screen, 3))
    if not todo:
        typer.echo("Nothing to review.")
        return
    wanted = set()
    for i in todo:
        wanted.update(i.source_pmids)
        wanted.update(p for p, g in grades.get(i.id, {}).items() if g >= 1)
    typer.echo(f"Loading {len(wanted)} abstracts ...")
    docs = fetch_docs(corpus, wanted)
    counts = {
        s: sum(i.review.status == s for i in items) for s in ("approved", "edited", "rejected")
    }
    typer.echo(
        f"{len(todo)} to review. So far: {counts}.\n"
        "Keys: a approve, e edit, r reject, s skip, q quit.\n"
    )
    for n, item in enumerate(todo, start=1):
        typer.secho(
            f"\n[{n}/{len(todo)}] {item.id}  {item.qtype}  {item.difficulty}  split {item.split}"
            f"  expected: {item.expected}  status: {item.review.status}",
            bold=True,
        )
        if item.review.note:
            typer.secho(f"  note: {item.review.note}", fg=typer.colors.YELLOW)
        if item.review.screen:
            colour = typer.colors.RED if item.review.screen == "reject" else typer.colors.MAGENTA
            typer.secho(
                f"  screening: {item.review.screen.upper()}  {item.review.screen_note}", fg=colour
            )
        if item.review.second:
            typer.secho(
                f"  second model: {item.review.second.upper()}  {item.review.second_note}",
                fg=typer.colors.MAGENTA,
            )
        if "original_question" in item.origin and item.origin["original_question"] != item.question:
            typer.echo(f"  (question before screening: {item.origin['original_question']})")
        if "original_key_facts" in item.origin:
            typer.echo(f"  (key facts before screening: {item.origin['original_key_facts']})")
        typer.secho(f"  Q: {item.question}", fg=typer.colors.CYAN)
        typer.echo(f"  Gold answer:\n{_wrap(item.gold_answer)}")
        for fact in item.key_facts:
            typer.echo(f"    - {fact}")
        for pmid in item.source_pmids:
            d = docs.get(pmid)
            if d:
                typer.secho(f"  Source PMID {pmid}: {d.title} ({d.journal}, {d.year})", bold=True)
                typer.echo(_wrap(d.abstract))
        others = sorted(
            (
                (g, p)
                for p, g in grades.get(item.id, {}).items()
                if g >= 1 and p not in item.source_pmids
            ),
            reverse=True,
        )
        if others:
            typer.echo("  Other papers the judge found relevant (2 = answers, 1 = partly):")
            for g, p in others[:6]:
                title = docs[p].title if p in docs else ""
                typer.echo(f"    [{g}] PMID {p}: {title[:110]}")
        key = _key("  a/e/r/s/q > ", "aersq")
        if key == "q":
            break
        if key == "s":
            continue
        if key == "a":
            item.review.status = "approved"
        elif key == "r":
            item.review.status = "rejected"
            reason = typer.prompt("  reason", default="", show_default=False)
            if reason:
                item.review.note = f"{item.review.note}; human: {reason}".lstrip("; ")
        elif key == "e":
            item.origin.setdefault("original_question", item.question)
            item.origin.setdefault("original_gold_answer", item.gold_answer)
            item.question = typer.prompt("  question", default=item.question)
            item.gold_answer = typer.prompt("  gold answer", default=item.gold_answer)
            facts = typer.prompt(
                "  key facts (separate with ' | ')", default=" | ".join(item.key_facts)
            )
            item.key_facts = [f.strip() for f in facts.split("|") if f.strip()]
            item.review.status = "edited"
        item.review.reviewed_at = date.today().isoformat()
        replace_item(item, golden)
    items = load_golden(golden, include_rejected=True)
    counts = {
        s: sum(i.review.status == s for i in items)
        for s in ("unreviewed", "approved", "edited", "rejected")
    }
    typer.echo(f"\nSaved {golden}: {counts}")


def _latest_run(name: str | None) -> Path:
    from medrag.eval.runner import RUNS_DIR

    runs = sorted(p for p in RUNS_DIR.glob("*") if p.is_dir() and (p / "results.jsonl").exists())
    if name:
        runs = [p for p in runs if name in p.name]
    # Labelling needs judged answers: skip retrieval-only and smoke runs.
    runs = [p for p in runs if not p.name.endswith("_smoke") and _has_judged_answers(p)]
    if not runs:
        raise typer.BadParameter("no run with judged answers; run `medrag eval --config ...` first")
    return runs[-1]


def _has_judged_answers(run_dir: Path) -> bool:
    with (run_dir / "results.jsonl").open(encoding="utf-8") as f:
        return any(json.loads(line).get("correctness") for line in f if line.strip())


@app.command()
def label(
    run_dir: Annotated[
        Path | None, typer.Argument(help="Run folder (default: the latest).")
    ] = None,
    n: Annotated[int, typer.Option(help="Answers to label in total.")] = 50,
    seed: int = 0,
    labeller: str = "owner",
    corpus: Path = Path("data/corpus"),
) -> None:
    """Label answers by hand (correctness and faithfulness), to check the LLM judge against a person.

    The judge's own verdicts are not shown, so they cannot sway you.
    """
    from datetime import date

    from medrag.eval import human
    from medrag.eval.draft import fetch_docs
    from medrag.eval.golden import load_golden

    run_dir = run_dir or _latest_run(None)
    records = [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines()]
    meta = json.loads((run_dir / "config.json").read_text())
    items = {i.id: i for i in load_golden(Path(meta["golden"]), include_rejected=True)}
    done = human.load_human()
    picked = human.pick_for_labelling(records, n, seed)
    todo = [r for r in picked if (r["id"], human.answer_sha(r["answer"])) not in done]
    typer.echo(
        f"{run_dir}: {len(picked)} answers picked, {len(picked) - len(todo)} labelled already."
    )
    if not todo:
        return
    docs = fetch_docs(corpus, {p for r in todo for p in r.get("passages", [])})
    for k, r in enumerate(todo, start=1):
        item = items[r["id"]]
        typer.secho(f"\n[{k}/{len(todo)}] {r['id']} ({r['qtype']})", bold=True)
        typer.secho(f"  Q: {item.question}", fg=typer.colors.CYAN)
        typer.echo(f"  Gold answer:\n{_wrap(item.gold_answer)}")
        for fact in item.key_facts:
            typer.echo(f"    - {fact}")
        typer.secho("  Passages the system was given:", bold=True)
        for num, pmid in enumerate(r.get("passages", []), start=1):
            d = docs.get(pmid)
            if d:
                typer.echo(f"  [{num}] {d.title} ({d.year})")
                typer.echo(_wrap(d.abstract, "      "))
        typer.secho("  System answer:", bold=True)
        typer.secho(_wrap(r["answer"]), fg=typer.colors.GREEN)
        c = _key("  Correct vs gold? c correct, p partial, i incorrect, s skip, q quit > ", "cpisq")
        if c == "q":
            break
        if c == "s":
            continue
        f = _key(
            "  Every claim supported by the passages it cites? y yes, p partly, n no > ", "ypn"
        )
        note = typer.prompt("  note (optional)", default="", show_default=False)
        human.save_human(
            human.HumanLabel(
                qid=r["id"],
                answer_sha=human.answer_sha(r["answer"]),
                correctness={"c": "correct", "p": "partial", "i": "incorrect"}[c],
                faithful={"y": "yes", "p": "partial", "n": "no"}[f],
                labeller=labeller,
                date=date.today().isoformat(),
                run=str(run_dir),
                note=note,
            )
        )
    typer.echo(f"\nLabels saved to {human.LABELS_PATH}. Next: `uv run medrag eval agreement`.")


@app.command()
def agreement(
    run_dir: Annotated[
        Path | None, typer.Argument(help="Run folder (default: the latest).")
    ] = None,
    record: Annotated[bool, typer.Option(help="Append a row to docs/RESULTS.md.")] = True,
    labeller: Annotated[
        str, typer.Option(help="Whose labels to compare with: 'owner' or e.g. 'model:fable-5.2'.")
    ] = "owner",
) -> None:
    """How often the LLM judge agrees with the hand labels (exact agreement and Cohen's kappa)."""
    from medrag.eval import human
    from medrag.eval.results import append_row, git_commit

    run_dir = run_dir or _latest_run(None)
    records = [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines()]
    meta = json.loads((run_dir / "config.json").read_text())
    labels = human.load_human(labeller=labeller)
    if not labels:
        raise typer.BadParameter(
            f"no labels by {labeller!r}; labellers so far: {human.labellers() or 'none'}"
        )
    result = human.agreement(records, labels)
    result["labeller"] = labeller
    (run_dir / "agreement.json").write_text(json.dumps(result, indent=2))
    typer.echo(f"labels by: {labeller}")
    for name in ("correctness", "faithfulness"):
        r = result[name]
        if not r["n"]:
            typer.echo(f"{name}: no labelled answers in this run")
            continue
        typer.echo(
            f"{name}: n={r['n']}  exact agreement {r['exact_agreement']:.3f}  kappa {r['kappa']:.3f}"
            f"  weighted kappa {r['weighted_kappa']:.3f}  binary agreement {r['binary_agreement']:.3f}"
        )
        typer.echo(f"  rows = labeller, columns = judge, classes {r['classes']}:")
        for cls, row in zip(r["classes"], r["confusion"], strict=True):
            typer.echo(f"    {cls:10s} {row}")
    c, f = result["correctness"], result["faithfulness"]
    if record and c["n"]:
        row = append_row(
            "Judge agreement with hand labels",
            "J",
            [
                meta["judge"],
                labeller,
                "judge_correctness_v1, judge_faithfulness_v1",
                str(run_dir),
                str(c["n"]),
                f"{c['exact_agreement']:.3f} / {c['kappa']:.3f} / {c['weighted_kappa']:.3f}",
                "n/a"
                if not f["n"]
                else f"{f['exact_agreement']:.3f} / {f['kappa']:.3f} / {f['weighted_kappa']:.3f}",
                git_commit(),
                _command_line(),
            ],
        )
        typer.echo(f"recorded as {row} in docs/RESULTS.md")


@app.command()
def ablation(
    grid: Annotated[str, typer.Option(help="A file in configs/eval/ablations/ (name or path).")],
    split: Annotated[str, typer.Option(help="dev (choose) or test (confirm once).")] = "dev",
    generate: Annotated[
        bool, typer.Option(help="Also answer and judge (Groq quota); default retrieval only.")
    ] = False,
    record: Annotated[
        bool, typer.Option(help="Write the table under 'Ablation summary' in docs/RESULTS.md.")
    ] = False,
    reuse: Annotated[
        bool, typer.Option(help="Use each row's latest complete run folder instead of running it.")
    ] = False,
    latency: Annotated[
        bool,
        typer.Option(help="Add the p95 retrieval time of these runs (off when runs used caches)."),
    ] = True,
) -> None:
    """Run each configuration of a grid on the same questions and print the ablation table."""
    from medrag.eval import ablation as ab

    g = ab.Grid.load(grid)
    keys = (
        ["ndcg@10", "recall@10", "recall@20", "correctness", "citation_recall"]
        if generate
        else ["ndcg@10", "recall@10", "recall@20"]
    )
    rows = ab.run_grid(g, split, generate=generate, reuse=reuse, progress=lambda m: None)
    delta_keys = ["ndcg@10", "recall@20"] + (["correctness"] if generate else [])
    md = ab.table(rows, keys, delta_keys, latency=latency)
    out = ab.write(rows, g, split, keys, _command_line())
    typer.echo(md)
    typer.echo(f"\nwritten to {out}")
    if not all(r.complete for r in rows):
        typer.secho("incomplete rows (quota or judge errors): not recorded", fg=typer.colors.YELLOW)
        return
    if record:
        ab.record(md, g, split, len(rows[0].records), _command_line())
        typer.echo("recorded in docs/RESULTS.md")


@app.command()
def compare(
    run_a: Annotated[Path, typer.Argument(help="Baseline run folder.")],
    run_b: Annotated[Path, typer.Argument(help="Changed run folder.")],
) -> None:
    """Is B really better than A? Paired bootstrap interval and permutation p-value per metric."""
    from medrag.eval import report

    def load(p: Path) -> list[dict]:
        return [json.loads(x) for x in (p / "results.jsonl").read_text().splitlines()]

    result = report.compare(load(run_a), load(run_b))
    typer.echo(f"B = {run_b.name}  minus  A = {run_a.name}  (same questions only)\n")
    typer.echo(
        f"{'metric':16s} {'n':>4s} {'A':>7s} {'B':>7s} {'B-A':>7s}  {'95% interval':>18s} "
        f"{'p':>7s}  wins/losses/ties"
    )
    for key, r in result.items():
        star = " *" if r["p"] < 0.05 else ""
        typer.echo(
            f"{key:16s} {r['n']:4d} {r['a']:7.3f} {r['b']:7.3f} {r['diff']:+7.3f}  "
            f"[{r['low']:+.3f}, {r['high']:+.3f}] {r['p']:7.4f}  {r['wins']}/{r['losses']}/{r['ties']}{star}"
        )
    typer.echo("\n* p < 0.05 (paired permutation test, 10,000 sign flips)")
