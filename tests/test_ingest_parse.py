from __future__ import annotations

import gzip
import io
import shutil
from pathlib import Path

from medrag.ingest.parse import Citation, Deletion, element_text, iter_pubmed

FIXTURES = Path(__file__).parent / "fixtures"
OLDER = FIXTURES / "pubmed_older.xml"
NEWER = FIXTURES / "pubmed_newer.xml"


def _by_pmid(path: Path) -> dict[int, Citation]:
    return {r.pmid: r for r in iter_pubmed(path) if isinstance(r, Citation)}


def test_reads_every_article_and_skips_books() -> None:
    records = list(iter_pubmed(OLDER))
    assert all(isinstance(r, Citation) for r in records)
    assert [r.pmid for r in records] == list(range(9000001, 9000014))  # 9000050 is a book


def test_structured_abstract_and_metadata() -> None:
    c = _by_pmid(OLDER)[9000001]
    assert c.title.startswith("Effect of daily walking")
    assert [(s.label, s.category) for s in c.sections] == [
        ("BACKGROUND", "BACKGROUND"),
        ("METHODS", "METHODS"),
        ("RESULTS", "RESULTS"),
        ("CONCLUSIONS", "CONCLUSIONS"),
    ]
    assert c.journal == "Journal of Test Medicine"
    assert c.journal_iso == "J Test Med"
    assert c.year == 2025
    assert c.languages == ["eng"]
    assert c.publication_types == ["Journal Article", "Randomized Controlled Trial"]
    assert c.mesh_terms == ["Hypertension", "Walking", "Humans"]
    # Major topic on the heading itself, or on one of its qualifiers.
    assert c.mesh_major == ["Hypertension", "Walking"]
    assert c.keywords == ["exercise", "aged"]
    assert c.doi == "10.1000/test.1"  # ArticleIdList wins over ELocationID
    assert c.pmcid == "PMC100001"
    assert c.status == "MEDLINE"
    assert c.date_revised == "2025-06-02"
    assert ("ErratumIn", 9000099) in c.comments_corrections


def test_inline_markup_keeps_words_apart_only_where_needed() -> None:
    text = _by_pmid(OLDER)[9000002].sections[0].text
    assert "0.7 mg/m3 of triethylene glycol" in text  # <sup> and <i> sit inside the sentence
    assert "days. IMPORTANCE Clean air" in text  # <b> heading gets spaces around it


def test_year_from_medline_date_and_other_languages() -> None:
    c = _by_pmid(OLDER)[9000002]
    assert c.year == 2025  # from "2025 Jan-Feb"
    assert c.languages == ["chi"]
    assert c.other_abstract_languages == ["chi"]
    assert c.journal_iso is None
    assert c.doi is None


def test_update_file_has_deletions_and_versions() -> None:
    records = list(iter_pubmed(NEWER))
    deletions = [r for r in records if isinstance(r, Deletion)]
    assert deletions == [Deletion((9000012,))]
    versions = {r.pmid: r.version for r in records if isinstance(r, Citation)}
    assert versions == {9000013: 1, 9000014: 2}


def test_gzip_path_and_open_stream_give_the_same_records(tmp_path: Path) -> None:
    gz = tmp_path / "x.xml.gz"
    with OLDER.open("rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    from_gz = [r.pmid for r in iter_pubmed(gz) if isinstance(r, Citation)]
    from_stream = [
        r.pmid for r in iter_pubmed(io.BytesIO(OLDER.read_bytes())) if isinstance(r, Citation)
    ]
    assert from_gz == from_stream == list(range(9000001, 9000014))


def test_memory_stays_flat_on_a_large_file(tmp_path: Path) -> None:
    """5,000 articles (3.5 MB of XML) parse in under 1.5 MB of Python memory: nothing piles up.

    Without ``root.clear()`` in the parser the peak is about 90 MB, so this test catches that mistake.
    """
    import tracemalloc

    article = OLDER.read_text().split("<PubmedArticle>")[1].split("</PubmedArticle>")[0]
    big = tmp_path / "big.xml"
    with big.open("w") as fh:
        fh.write("<PubmedArticleSet>\n")
        for _ in range(5_000):
            fh.write(f"<PubmedArticle>{article}</PubmedArticle>\n")
        fh.write("</PubmedArticleSet>\n")
    assert big.stat().st_size > 3_500_000

    tracemalloc.start()
    count = sum(1 for _ in iter_pubmed(big))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert count == 5_000
    assert peak < 1_500_000


def test_element_text_none_is_empty() -> None:
    assert element_text(None) == ""
