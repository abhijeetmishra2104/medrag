# Data card: MedRAG PubMed corpus

> **Research answers, not medical advice.** This corpus holds summaries of published research. Nothing in
> it, or in answers built from it, is advice about anyone's health.

## Summary

| | |
|---|---|
| What | 264,503 English abstracts of biomedical research papers, with title and metadata |
| Unit | One paper = PMID, title, abstract (with section labels), journal, year, publication types, MeSH terms, keywords, DOI |
| Source | PubMed 2026 annual baseline from the U.S. National Library of Medicine (NLM), 10 files: `pubmed26n1291` to `pubmed26n1300` |
| Time span | 96.6% published in 2025; 98% of PMIDs lie between 40,301,759 and 40,598,910 |
| Format | 6 parquet files of up to 50,000 rows (zstd), 351 MB, plus `manifest.json` |
| Rebuild | `uv run medrag ingest`: 1.1 GB of downloads; 296 s on an Apple M3 laptop including downloads, 179–198 s when the files are already on disk; peak memory 524 MB |
| Not in the repo | The data itself. Only the code that re-creates it is committed |

## Source and licence

The citations come from the [PubMed baseline](https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/), which NLM
rebuilds every December and updates daily. NLM's terms (in the README of that folder, checked 2026-12-13)
say:

- The data is free: no fees or royalties.
- Users must credit NLM as the source clearly. **Source: U.S. National Library of Medicine, PubMed.**
- Users must not use the PubMed name or logo for their own product, or suggest that NLM endorses it.
  MedRAG is not affiliated with or endorsed by NLM.
- Anyone who redistributes the data must keep it current, or say clearly that it is not current.
- Some abstracts may be protected by copyright held by publishers or authors.

Because of the last two points this repository ships the scripts, not the data. Anyone can rebuild the same
corpus from NLM's files; every file is checked against NLM's published MD5 checksum, and the manifest records
those checksums. The corpus is a snapshot of the 2026 baseline and **is not current**: it does not include
corrections, retractions or new papers published after that baseline. NLM removes a baseline from its server
when the next one is released, so the exact file names above stop working after that; the pipeline then needs
the new file names in `configs/default.yaml`.

## Contents of one document

| Field | Type | Notes |
|---|---|---|
| `pmid` | int64 | PubMed ID, unique in the corpus |
| `version` | int16 | Citation version (almost always 1) |
| `title` | string | Cleaned; brackets around translated titles removed |
| `abstract` | string | Cleaned; one line per section, as `LABEL: text` when the abstract is structured |
| `sections` | list of (label, category, text) | The abstract's sections; `category` is NLM's normalised label (BACKGROUND, METHODS, RESULTS, ...) |
| `journal`, `journal_iso` | string | Full and abbreviated journal name |
| `year` | int16 | Publication year from the journal issue date |
| `languages` | list of string | Language of the full article (the abstract is always English) |
| `publication_types` | list of string | For example Journal Article, Review, Randomized Controlled Trial, Preprint |
| `mesh_terms`, `mesh_major` | list of string | Medical Subject Headings, and those marked as a main topic. Empty when NLM has not indexed the paper yet |
| `keywords` | list of string | Author keywords |
| `doi`, `pmcid` | string | Links to the article and to free full text in PubMed Central, when they exist |
| `status` | string | NLM processing state (MEDLINE, PubMed-not-MEDLINE, Publisher, In-Process, ...) |
| `date_revised` | date | When NLM last revised the record |
| `has_erratum`, `has_expression_of_concern` | bool | A correction or a concern notice exists for this paper |
| `n_words` | int32 | Words in the abstract |
| `source_file` | string | The baseline file the record came from |

## How the corpus was built

1. **Download.** Each baseline file is streamed to disk, resumed with an HTTP range request if the connection
   drops, and accepted only if its MD5 matches NLM's `.md5` file. At most one request every two seconds.
2. **Parse.** The XML (about 400 MB per file unzipped) is read as a stream, one article at a time, so memory
   stays flat. Book chapters are skipped.
3. **Clean.** HTML escapes and leftover tags (`&lt;sec&gt;`, `<p>`) are removed; Unicode is normalised (NFKC:
   thin and no-break spaces become spaces, µ becomes μ, full-width punctuation becomes ASCII); invisible
   characters and copyright lines at the end of abstracts are removed.
4. **Filter**, in this order (the first matching rule wins):

   | Rule | Why it is safe |
   |---|---|
   | no abstract | Nothing to retrieve or cite (letters, comments, old records) |
   | notice | Errata, retraction notices and expressions of concern. Their "abstract" is one line like `[This corrects the article DOI: ...]` |
   | retracted or replaced | Marked "Retracted Publication", or linked to a retraction or to a corrected republication. A research assistant must not cite withdrawn work |
   | truncated | The publisher cut the abstract with `[...]` (mostly editorials) |
   | too short | Under 30 words. In a sample these were placeholders: `Not Available.`, a trial registration number alone, rating tables made of `[Formula: see text]` |
   | not English | Under 5% of words are common English function words ("the", "of", "and"). The article-language tag is not used: NLM stores the English abstract of a foreign-language article, and some `eng`-tagged records have French abstracts |
   | superseded by update | A preprint or earlier version whose newer version (NLM `UpdateIn` link) is also in the corpus |
   | near duplicate | Abstract shares at least 80% of its 5-word sequences (estimated with MinHash) with an earlier document. Found: the same review in two journals, guidelines published in several journals, preprint and journal versions |

5. **Deduplicate by PMID.** Files are read newest first and the first version of each PMID is kept; PMIDs
   listed as deleted in a newer file are dropped. In this baseline every PMID appears once, so these rules
   remove nothing today; they matter for NLM's daily update files.
6. **Write.** Documents go into parquet shards with a fixed schema, and `manifest.json` records the source
   files and checksums, the settings, the count removed by each rule, every near-duplicate pair, and the
   SHA-256 of every shard. Running the command again with the same settings changes nothing.

## Statistics

Produced by `uv run python scripts/corpus_stats.py` on the corpus built by `uv run medrag ingest` at
commit `4805eab`. Token counts use the tokenizer of `BAAI/bge-base-en-v1.5`.

Corpus: `data/corpus`, 264,503 documents, built 2026-12-13T07:30:15Z.

#### Counts at each filter stage

| Stage | Count | Share of citations read |
|---|---|---|
| citations read | 300,000 | 100.0% |
| deleted | -0 | 0.0% |
| older version | -0 | 0.0% |
| no abstract | -32,811 | 10.9% |
| notice | -1,500 | 0.5% |
| retracted or replaced | -55 | 0.0% |
| truncated | -291 | 0.1% |
| too short | -689 | 0.2% |
| not english | -11 | 0.0% |
| superseded by update | -53 | 0.0% |
| near duplicate | -87 | 0.0% |
| **documents kept** | **264,503** | 88.2% |

#### Source files

| File | MD5 | Citations | Survived cleaning |
|---|---|---|---|
| `pubmed26n1300.xml.gz` | `8ad8fcdf988f9a90a4c65e1a357a51dc` | 30,000 | 26,774 |
| `pubmed26n1299.xml.gz` | `86cc5d9f3b29790afa083dbb8b95ffab` | 30,000 | 26,520 |
| `pubmed26n1298.xml.gz` | `cc1a737525cda0372de3e6b6e2a0ab97` | 30,000 | 25,803 |
| `pubmed26n1297.xml.gz` | `5ec092065a83e4021059b2a80fd3bec0` | 30,000 | 26,489 |
| `pubmed26n1296.xml.gz` | `a65a4f6a9e2e3cbc90754ce094fbd846` | 30,000 | 26,278 |
| `pubmed26n1295.xml.gz` | `7096e9d90d80f076f3659b833d59207a` | 30,000 | 27,058 |
| `pubmed26n1294.xml.gz` | `c6aa0cfb7a7785243a23cecb85b70429` | 30,000 | 26,362 |
| `pubmed26n1293.xml.gz` | `adedb82c6fe8c4efdd95928d76ae3025` | 30,000 | 26,618 |
| `pubmed26n1292.xml.gz` | `4ed2ae3afbf7833a164b567e7d31fcfd` | 30,000 | 26,431 |
| `pubmed26n1291.xml.gz` | `6b40c66f54b52fe64d9e156ef6f6ff19` | 30,000 | 26,310 |

#### Length

| Measure | min | p1 | p5 | p25 | median | p75 | p95 | p99 | max | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| abstract, words | 30 | 62 | 111 | 178 | 224 | 262 | 350 | 442 | 2058 | 225 |
| abstract, bge tokens | 35 | 97 | 165 | 267 | 343 | 422 | 569 | 720 | 5363 | 352 |
| title + abstract, bge tokens | 41 | 119 | 186 | 291 | 369 | 450 | 599 | 750 | 5373 | 378 |

Title + abstract longer than 512 tokens (the embedding model's limit): 34,102 documents (12.9%). Longer than 256 tokens: 221,940 (83.9%).

#### Publication year

| Year | Documents | Share |
|---|---|---|
| before 2020 | 55 | 0.0% |
| 2020 | 201 | 0.1% |
| 2021 | 495 | 0.2% |
| 2022 | 1,075 | 0.4% |
| 2023 | 1,426 | 0.5% |
| 2024 | 2,661 | 1.0% |
| 2025 | 255,619 | 96.6% |
| 2026 | 2,971 | 1.1% |

#### Publication types (a paper can have several)

| Type | Documents | Share |
|---|---|---|
| Journal Article | 263,306 | 99.5% |
| Review | 29,295 | 11.1% |
| Case Reports | 11,085 | 4.2% |
| Systematic Review | 6,373 | 2.4% |
| Comparative Study | 5,958 | 2.3% |
| Multicenter Study | 4,649 | 1.8% |
| Randomized Controlled Trial | 4,587 | 1.7% |
| English Abstract | 4,011 | 1.5% |
| Meta-Analysis | 3,522 | 1.3% |
| Observational Study | 3,508 | 1.3% |
| Research Support, Non-U.S. Gov't | 3,031 | 1.1% |
| Preprint | 2,572 | 1.0% |
| Validation Study | 1,386 | 0.5% |
| Scoping Review | 1,070 | 0.4% |
| Evaluation Study | 719 | 0.3% |

#### Indexing status

| NLM status | Documents | Share |
|---|---|---|
| MEDLINE | 163,639 | 61.9% |
| PubMed-not-MEDLINE | 90,333 | 34.2% |
| Publisher | 10,455 | 4.0% |
| In-Process | 69 | 0.0% |
| In-Data-Review | 7 | 0.0% |

#### Other properties

| Property | Documents | Share |
|---|---|---|
| has MeSH terms | 163,632 | 61.9% |
| structured abstract (2+ labelled sections) | 93,415 | 35.3% |
| article language is not English | 4,037 | 1.5% |
| has a published erratum | 2,450 | 0.9% |
| has an expression of concern | 12 | 0.0% |
| has a DOI | 262,661 | 99.3% |
| free full text in PubMed Central | 157,135 | 59.4% |

MeSH terms per document, when present: median 11, mean 10.7.

#### Journals (7,994 distinct; top 15)

| Journal | Documents | Share |
|---|---|---|
| Scientific reports | 7,993 | 3.0% |
| PloS one | 4,441 | 1.7% |
| Cureus | 3,774 | 1.4% |
| International journal of molecular sciences | 2,411 | 0.9% |
| Nature communications | 1,977 | 0.7% |
| International journal of biological macromolecules | 1,774 | 0.7% |
| bioRxiv : the preprint server for biology | 1,559 | 0.6% |
| Journal of clinical medicine | 1,513 | 0.6% |
| Materials (Basel, Switzerland) | 1,225 | 0.5% |
| Frontiers in immunology | 1,159 | 0.4% |
| ACS applied materials & interfaces | 1,048 | 0.4% |
| Molecules (Basel, Switzerland) | 997 | 0.4% |
| Frontiers in public health | 941 | 0.4% |
| Angewandte Chemie (International ed. in English) | 913 | 0.3% |
| Sensors (Basel, Switzerland) | 875 | 0.3% |

The top 15 journals hold 12.3% of documents.

#### Main MeSH topics (top 20, among documents that have MeSH)

| MeSH heading (major topic) | Documents |
|---|---|
| Neoplasms | 3,572 |
| COVID-19 | 3,042 |
| Anti-Bacterial Agents | 2,703 |
| Antineoplastic Agents | 2,419 |
| Brain | 2,259 |
| Breast Neoplasms | 2,089 |
| Machine Learning | 1,944 |
| Lung Neoplasms | 1,818 |
| Water Pollutants, Chemical | 1,805 |
| Postoperative Complications | 1,773 |
| Gastrointestinal Microbiome | 1,661 |
| Nanoparticles | 1,650 |
| Artificial Intelligence | 1,644 |
| Magnetic Resonance Imaging | 1,489 |
| Inflammation | 1,433 |
| Diabetes Mellitus, Type 2 | 1,417 |
| Depression | 1,413 |
| Plant Extracts | 1,373 |
| Environmental Monitoring | 1,279 |
| Deep Learning | 1,270 |

## Known biases and limitations

- **One year of research.** 96.6% of papers are from 2025. Older landmark trials and textbook knowledge are
  missing unless a 2025 review summarises them. Answers will reflect what was published in 2025, not the
  whole evidence base. This was chosen on purpose: the default answer model (`openai/gpt-oss-120b`) has a
  knowledge cut-off of June 2024 according to its model card, so it cannot answer these questions from
  memory and has to use the retrieved papers.
- **Abstracts, not full papers.** Abstracts report the headline result. Limitations, subgroup results and
  side effects in the full text are not visible to the system.
- **Not all of it is medicine.** PubMed indexes life-science, chemistry and materials journals too
  (Materials, ACS Applied Materials & Interfaces, Angewandte Chemie are in the top 15). These papers are
  noise for clinical questions.
- **Uneven quality and peer review.** 4.0% of records are still in "Publisher" state (not yet checked by NLM,
  usually no MeSH terms); 1.0% are preprints, which are not peer reviewed; 4.2% are case reports. Randomised
  controlled trials are only 1.7% and meta-analyses 1.3%. Publication types are kept so that later steps can
  weight or filter by evidence level.
- **MeSH terms are missing for 38.1% of documents** (all non-MEDLINE journals and recent records), so any
  filter that relies on MeSH will silently skip those papers.
- **Concentrated publishers.** Large open-access journals (Scientific Reports 3.0%, PLoS One 1.7%, Cureus
  1.4%) are over-represented compared with their weight in clinical practice.
- **English only.** Research published only in other languages is absent; 1.5% of documents are
  foreign-language articles that have an English abstract.
- **Inherited biases of the literature.** Positive results are published more often than negative ones,
  and research populations are not representative of all patients. The corpus cannot correct this.
- **Not measured:** the geographic origin of the research and the sex or age make-up of study populations.
- **Snapshot.** Corrections and retractions issued after the 2026 baseline are not reflected.

## Keeping the corpus fresh (design, not built)

NLM publishes daily update files (`pubmed26n1335.xml.gz` onward) with new citations, revised citations and
`<DeleteCitation>` blocks. The pipeline already handles all three when such files are listed before the
baseline files: newest file first, the first version of a PMID wins, deletions remove a PMID. A production
setup would run nightly: download only the new update files (the manifest records which files were used),
build a small "delta" of new, changed and deleted PMIDs, and apply it to the search indexes as inserts,
updates and deletes keyed by PMID, instead of rebuilding everything.
