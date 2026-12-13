"""Print statistics about the built corpus as Markdown tables, for docs/DATA_CARD.md.

    uv run python scripts/corpus_stats.py [data/corpus]

Streams the parquet shards column by column, so it runs in little memory. Token counts use the tokenizer of
the default embedding model (BAAI/bge-base-en-v1.5, downloaded from the Hugging Face Hub on first use),
because that is the length that matters for embedding: the model reads at most 512 tokens.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from medrag.ingest.build import read_corpus

TOKENIZER = "BAAI/bge-base-en-v1.5"
MAX_TOKENS = 512


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def quantile_row(name: str, values: np.ndarray) -> list[object]:
    qs = np.percentile(values, [1, 5, 25, 50, 75, 95, 99])
    return [
        name,
        int(values.min()),
        *(round(q) for q in qs),
        int(values.max()),
        f"{values.mean():.0f}",
    ]


def main(corpus: Path) -> None:
    manifest = json.loads((corpus / "manifest.json").read_text())
    n = manifest["documents"]
    tok = Tokenizer.from_pretrained(TOKENIZER)
    tok.no_truncation()
    tok.no_padding()

    words: list[int] = []
    abstract_tokens: list[int] = []
    doc_tokens: list[int] = []
    pub_types: Counter[str] = Counter()
    status: Counter[str] = Counter()
    journals: Counter[str] = Counter()
    mesh_major: Counter[str] = Counter()
    years: Counter[int | None] = Counter()
    has_mesh = structured = non_eng_tag = erratum = concern = has_doi = has_pmc = 0
    mesh_counts: list[int] = []

    columns = [
        "title", "abstract", "sections", "n_words", "publication_types", "status", "journal",
        "mesh_terms", "mesh_major", "languages", "year", "has_erratum",
        "has_expression_of_concern", "doi", "pmcid",
    ]  # fmt: skip
    for batch in read_corpus(corpus, columns):
        rows = batch.to_pylist()
        titles = [r["title"] for r in rows]
        abstracts = [r["abstract"] for r in rows]
        enc_abs = tok.encode_batch(abstracts)
        enc_doc = tok.encode_batch(list(zip(titles, abstracts, strict=True)))
        abstract_tokens += [len(e.ids) for e in enc_abs]
        doc_tokens += [len(e.ids) for e in enc_doc]
        for r in rows:
            words.append(r["n_words"])
            pub_types.update(set(r["publication_types"]))
            status[r["status"] or "unknown"] += 1
            journals[r["journal"] or "unknown"] += 1
            mesh_major.update(r["mesh_major"])
            years[r["year"]] += 1
            mesh_counts.append(len(r["mesh_terms"]))
            has_mesh += bool(r["mesh_terms"])
            structured += sum(1 for s in r["sections"] if s["label"]) >= 2
            non_eng_tag += "eng" not in r["languages"]
            erratum += r["has_erratum"]
            concern += r["has_expression_of_concern"]
            has_doi += bool(r["doi"])
            has_pmc += bool(r["pmcid"])

    w, at, dt = np.array(words), np.array(abstract_tokens), np.array(doc_tokens)
    out: list[str] = []
    out.append(f"Corpus: `{corpus}`, {n:,} documents, built {manifest['created_at']}.\n")

    out.append("### Counts at each filter stage\n")
    counts = manifest["counts"]
    read = counts["citations_read"]
    rows_ = [["citations read", f"{read:,}", "100.0%"]]
    rows_ += [
        [k.removeprefix("dropped:").replace("_", " "), f"-{v:,}", pct(v, read)]
        for k, v in counts.items()
        if k.startswith("dropped:")
    ]
    rows_.append(
        ["**documents kept**", f"**{counts['documents']:,}**", pct(counts["documents"], read)]
    )
    out.append(table(["Stage", "Count", "Share of citations read"], rows_))

    out.append("\n### Source files\n")
    out.append(
        table(
            ["File", "MD5", "Citations", "Survived cleaning"],
            [
                [f"`{f['name']}`", f"`{f['md5']}`", f"{f['citations']:,}", f"{f['candidates']:,}"]
                for f in manifest["source"]["files"]
            ],
        )
    )

    out.append("\n### Length\n")
    out.append(
        table(
            ["Measure", "min", "p1", "p5", "p25", "median", "p75", "p95", "p99", "max", "mean"],
            [
                quantile_row("abstract, words", w),
                quantile_row("abstract, bge tokens", at),
                quantile_row("title + abstract, bge tokens", dt),
            ],
        )
    )
    out.append(
        f"\nTitle + abstract longer than {MAX_TOKENS} tokens (the embedding model's limit): "
        f"{int((dt > MAX_TOKENS).sum()):,} documents ({pct(int((dt > MAX_TOKENS).sum()), n)}). "
        f"Longer than 256 tokens: {int((dt > 256).sum()):,} ({pct(int((dt > 256).sum()), n)}).\n"
    )

    out.append("### Publication year\n")
    year_rows = []
    old = sum(v for y, v in years.items() if y is not None and y < 2020)
    if old:
        year_rows.append(["before 2020", f"{old:,}", pct(old, n)])
    for y in sorted(y for y in years if y is not None and y >= 2020):
        year_rows.append([y, f"{years[y]:,}", pct(years[y], n)])
    if years[None]:
        year_rows.append(["unknown", f"{years[None]:,}", pct(years[None], n)])
    out.append(table(["Year", "Documents", "Share"], year_rows))

    out.append("\n### Publication types (a paper can have several)\n")
    out.append(
        table(
            ["Type", "Documents", "Share"],
            [[t, f"{c:,}", pct(c, n)] for t, c in pub_types.most_common(15)],
        )
    )

    out.append("\n### Indexing status\n")
    out.append(
        table(
            ["NLM status", "Documents", "Share"],
            [[s, f"{c:,}", pct(c, n)] for s, c in status.most_common()],
        )
    )

    out.append("\n### Other properties\n")
    mc = np.array(mesh_counts)
    out.append(
        table(
            ["Property", "Documents", "Share"],
            [
                ["has MeSH terms", f"{has_mesh:,}", pct(has_mesh, n)],
                [
                    "structured abstract (2+ labelled sections)",
                    f"{structured:,}",
                    pct(structured, n),
                ],
                ["article language is not English", f"{non_eng_tag:,}", pct(non_eng_tag, n)],
                ["has a published erratum", f"{erratum:,}", pct(erratum, n)],
                ["has an expression of concern", f"{concern:,}", pct(concern, n)],
                ["has a DOI", f"{has_doi:,}", pct(has_doi, n)],
                ["free full text in PubMed Central", f"{has_pmc:,}", pct(has_pmc, n)],
            ],
        )
    )
    out.append(
        f"\nMeSH terms per document, when present: median {int(np.median(mc[mc > 0]))}, "
        f"mean {mc[mc > 0].mean():.1f}.\n"
    )

    out.append(f"### Journals ({len(journals):,} distinct; top 15)\n")
    out.append(
        table(
            ["Journal", "Documents", "Share"],
            [[j, f"{c:,}", pct(c, n)] for j, c in journals.most_common(15)],
        )
    )
    top15 = sum(c for _, c in journals.most_common(15))
    out.append(f"\nThe top 15 journals hold {pct(top15, n)} of documents.\n")

    out.append("### Main MeSH topics (top 20, among documents that have MeSH)\n")
    out.append(
        table(
            ["MeSH heading (major topic)", "Documents"],
            [[m, f"{c:,}"] for m, c in mesh_major.most_common(20)],
        )
    )
    print("\n".join(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/corpus"))
