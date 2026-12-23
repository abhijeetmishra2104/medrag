# Training data card: medrag-train-v1

Query–passage pairs with hard negatives, used to fine-tune the retrieval embedding model and the reranker.
Every number below comes from a run of this repository's code. The measured tables can be regenerated with
`uv run python scripts/training_data_card.py --job full` (tables here are from commit 133218f).

## What it is

| | |
|---|---|
| Rows | 67,984 (train 64,554, validation 3,430) |
| Papers | 23,932 (train 22,726, validation 1,206); one passage per paper |
| Queries | Synthetic, written by `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), three styles per passage: keyword, natural question, clinical phrasing |
| Positive | The passage the query was written for: the first chunk (title + abstract text) of a PubMed paper in this project's corpus |
| Hard negatives | Up to 10 per query (median 10), from the project's own hybrid search, filtered with the `ncbi/MedCPT-Cross-Encoder` score |
| Files | `train.parquet`, `validation.parquet` (with text); `train_ids.parquet`, `validation_ids.parquet` (chunk ids only; text is rebuilt from the chunk files); `stats.json` |
| Where | Private Kaggle dataset `medrag-train-v1`. Not public: the passages are PubMed abstracts, whose copyright stays with the publishers. |
| Cost | Zero. 11.13 GPU hours of query generation and 1.36 GPU hours of scoring on free Kaggle T4 GPUs |

Columns: `qid`, `split`, `style`, `query`, `chunk_id`, `pmid`, `positive`, `positive_point_id`,
`positive_score` (MedCPT logit), `negatives`, `negative_point_ids`, `negative_pmids`, `negative_scores`
(MedCPT logits, hardest first), `negative_ranks` (rank in the hybrid list), `model`.

## How it was made

1. **Held out first.** 2,472 PMIDs that no training row may use as a positive or negative: every source and
   every relevant paper (grade ≥ 1) of the project's question sets (1,458), the 1,000 PubMedQA test papers,
   corpus papers matching relevant BEIR documents by title (14, TREC-COVID), their near-duplicates (MinHash
   Jaccard ≥ 0.5; none found), and the prompt's worked example. 5,658 evaluation questions are kept for the
   query check.
2. **Sample.** 24,000 papers from 262,896 eligible, stratified over 24 topics (spherical k-means on the
   baseline embeddings), 7 publication-type groups and 4 year bands (404 strata, at least 2 per stratum).
3. **Generate.** One prompt with one worked example asks for three queries in JSON, written as a searcher
   who has not seen the paper, without copying phrases or giving results. Temperature 0.7, top-p 0.9.
4. **Rule checks.** Length per style, mentions of the source ("this study"), a run of 6+ words copied from
   the passage, result numbers from the passage, duplicates, and near-copies of evaluation questions
   (exact match or word-bigram Jaccard ≥ 0.6).
5. **Round trip.** The query must find its own paper in the top 20 of the project's default hybrid search.
6. **Hard negatives.** The first 20 hybrid results that are not the query's own paper and not held out are
   scored with MedCPT together with the positive. Dropped: logit ≥ 0, or ≥ the positive's logit, and a
   second chunk of the same paper. Up to 10 kept, hardest first.
7. **Split.** Papers are joined into near-duplicate clusters (MinHash Jaccard ≥ 0.5) and a whole cluster goes
   to validation with probability 5% (stable hash). Training negatives that are validation positives are
   removed (2,744).
8. **Leak check.** The export refuses to write if any held-out PMID or evaluation question is found, and
   `tests/test_trainset_no_leakage.py` repeats the check on the written files from the evaluation files
   themselves.

## Counts at each stage

| Stage | Count | Kept from previous |
|---|---|---|
| Papers in the corpus | 264,503 |  |
| Held out and in the corpus | 1,473 |  |
| Passages sampled (one per paper, stratified) | 24,000 |  |
| Passages with generated queries | 24,000 | 100.0% |
| Queries generated (3 styles per passage) | 72,000 |  |
| Queries passing the rule checks | 69,472 | 96.5% |
| Queries passing the round trip (own paper in hybrid top 20) | 68,670 | 98.8% |
| Queries with at least one hard negative, written | 67,984 | 99.0% |
|   train | 64,554 |  |
|   validation | 3,430 |  |

## Rule-check rejections (share of all generated queries)

| Reason | All | keyword | question | clinical |
|---|---|---|---|---|
| copies_passage | 2,421 (3.4%) | 77 (0.3%) | 511 (2.1%) | 1,833 (7.6%) |
| has_result_number | 75 (0.1%) | 9 (0.0%) | 12 (0.1%) | 54 (0.2%) |
| mentions_source | 26 (0.0%) | 0 (0.0%) | 8 (0.0%) | 18 (0.1%) |
| length | 4 (0.0%) | 4 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| duplicate | 2 (0.0%) | 2 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| evaluation overlap | 0 | 0 | 0 | 0 |
| kept | 69,472 (96.5%) | 23,908 (99.6%) | 23,469 (97.8%) | 22,095 (92.1%) |

## Round trip: where the query's own paper lands

Queries that passed the rule checks (69,472), searched once with the baseline models.

| List | @1 | @5 | @20 | @100 |
|---|---|---|---|---|
| dense (bge-base) | 87.6% | 96.2% | 98.6% | 99.6% |
| hybrid (default) | 88.2% | 96.7% | 98.8% | 99.7% |
| BM25 (own chunk) | 70.0% | 84.9% | 91.1% | 95.5% |

Kept by the round trip per style: keyword 99.1%, question 97.9%, clinical 99.6%. The cut-off is top 20, not
top 1, on purpose: the 11.8% of queries the baseline does not rank first are the ones fine-tuning should learn.

## Coverage: sample against corpus

| Publication-type group | Corpus | Sample |
|---|---|---|
| other article | 79.04% | 77.55% |
| review | 10.79% | 11.13% |
| case report | 4.16% | 4.43% |
| systematic review / meta-analysis | 2.64% | 2.92% |
| randomized trial | 1.73% | 1.93% |
| observational study | 1.32% | 1.55% |
| other clinical trial | 0.32% | 0.50% |

| Year band | Corpus | Sample |
|---|---|---|
| 2025 | 96.64% | 94.98% |
| <=2023 | 1.23% | 1.64% |
| >=2026 | 1.12% | 1.82% |
| 2024 | 1.01% | 1.56% |

The 24 topics (named by their typical MeSH terms) are within 0.1 percentage points of their corpus share;
the full table is in the generator script's output. The corpus, and so the data, includes chemistry,
materials and environmental science journals indexed in PubMed (for example "Catalysis, Water Pollutants,
Chemical, Electrochemical Techniques", 4.36% of the corpus).

## Hard negatives and false negatives

A false negative is a "negative" that in fact answers the query; training would teach the model to push a
correct answer away. To measure it, the project's evaluation judge (NVIDIA Nemotron 3 Ultra, the same prompt
as the relevance labels: 2 = answers, 1 = partly relevant, 0 = not relevant) graded the positive, the top 3
candidates and 3 random candidates of 150 random queries (900 candidates).

Positives: 147 graded 2, 3 graded 1, 0 graded 0.

| Candidates | Share kept | Judged partly relevant or better | Judged to answer the query |
|---|---|---|---|
| All 20 hybrid candidates, no filter | 100% | 30.7% | 6.2% |
| Skip the top 3 ranks (common heuristic) | 67.8% | 22.6% | 3.9% |
| MedCPT logit < 4 and below the positive | 80.4% | 23.2% | 2.2% |
| **MedCPT logit < 0 and below the positive (used)** | 68.1% | 19.9% | 1.3% |
| Both: skip top 3 and logit < 0 | 52.6% | 16.5% | 1.3% |

By candidate rank, the share that answers the query: ranks 1–3 11.0%, ranks 4–10 3.9%, beyond 10 3.9%. By
MedCPT logit: below −4 0.8%, −4 to 0 2.9%, 0 to 4 7.2%, 4 to 8 12.0%, 8 and above 30.7%. A pilot of 150
queries on separate data gave the same picture (7.4% → 0.7%). About one kept negative in five is on the
same topic without answering the query: that is what a hard negative is meant to be.

| Candidates dropped (all queries) | Count |
|---|---|
| MedCPT logit ≥ 0 | 335,945 |
| Another chunk of a paper already kept | 43,063 |
| Logit ≥ the positive's | 1,218 |
| Queries left with no negative (removed) | 683 |

Negatives per query: 10 for 55,377 queries; 1–9 for the remaining 12,607.

## Manual quality audit

100 rows drawn at random from the training split (stratified by style) were read in full and labelled
good / borderline / bad. **This review was done by a language model (Fable 5.2) standing in for the
project owner**, recorded as `model:fable-5.2` in `audit_labels.jsonl`; a human review is still to come.

| | Good | Borderline | Bad |
|---|---|---|---|
| All (100) | 90 | 10 | 0 |
| keyword (33) | 33 | 0 | 0 |
| question (33) | 31 | 2 | 0 |
| clinical (34) | 26 | 8 | 0 |

Good share 0.90 (95% Wilson interval 0.83–0.95). Problems found: the query asks for something the passage
does not show (6), too vague to point to this paper (3), one wrong detail (1). The main failure: the
clinical style wraps a mouse, cell or single-case study in "in patients with …", for example "Does
Atractylenolide-1 reduce intestinal inflammation and restore the mucosal barrier in ulcerative colitis
patients?" for a study in mice and Caco-2 cells. The clinical style is also asked for on non-clinical papers
(physics, materials), where it reads oddly.

## Examples

Kept (train split):

| Style | Query | Positive (title) | Hardest kept negative (title, MedCPT logit) |
|---|---|---|---|
| question | How do genes that escape X-chromosome inactivation contribute to intellectual disability in women? | Escape genes from X-chromosome inactivation: new insights into candidate genes for intellectual disability in … | Reproductive and cognitive phenotypes in carriers of recessive pathogenic variants (−1.17) |
| clinical | What is the change in physical fitness over time among 3-5 year old children in Macao, and how does it relate to growth and development? | Temporal trends in physical fitness among preschoolers from Macao Special Administrative Region between 2002 a… | Do physical fitness and motor skill performances in underweight children differ from normal weight peers? A me… (−1.78) |
| question | Can cellulose films made with thioctic acid extend the shelf life of fresh fruits? | Thioctic acid driven chemical cross-linking of cellulose chains for fabricating high-performance cellulose films as food packaging | Application of edible films from fermented Opuntia cochenillifera mucilage in the preservation of minimally processed fruits (−1.69) |

In the last example, "Recent advances in polysaccharide-based edible films/coatings for food preservation"
(logit 8.05) was dropped: a review that may well answer the question.

Rejected:

| Reason | Style | Query |
|---|---|---|
| copies the passage | clinical | Does the ratio of residual to total lung capacity at diagnosis predict survival in non-small cell lung cancer patients undergoing standard treatment? |
| result number | clinical | In patients with keratoconus, does accelerated cross-linking with dextran-free riboflavin at 7.2 J/cm2 improve visual acuity and stabilize corneal shape over six months? |
| duplicate | keyword | statins for HIV patients heart disease prevention |
| round trip (own paper at rank 135) | question | What new natural compounds do fungi produce and how are their structures determined? |
| round trip (own paper at rank 23) | question | How does genetic variation change across the geographic ranges of different species? |

The rules also reject some fair queries: "Does socioeconomic status affect opioid use after hip fracture
surgery?" shares six words in a row with its passage.

## Known limits

- All queries are synthetic, from one model and one prompt. The evaluation sets, written by people and from
  public benchmarks, are what show whether training on them transfers.
- Three queries per passage: rows of one passage are correlated (they are always in the same split).
- Negatives depend on the baseline hybrid search and on MedCPT; 1.3% are still judged to answer the query.
- The corpus is mostly 2025 papers; older literature is barely covered.
- No real (human-labelled) training pairs were added: the public medical sets are this project's benchmarks
  or are built from article titles.

## Licence and source

Passages: abstracts from PubMed, courtesy of the U.S. National Library of Medicine; copyright of each abstract
stays with its publisher, so the data is kept private and used for research. Queries: generated with
Qwen3-4B-Instruct-2507 (Apache-2.0). Scores: MedCPT cross-encoder, released by NCBI.
