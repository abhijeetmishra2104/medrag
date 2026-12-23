"""Streaming parser for PubMed citation XML (baseline and daily update files).

A baseline file is about 400 MB of XML once unzipped. We never hold it in memory: ``iterparse`` reads the
gzip stream piece by piece, we turn each finished ``<PubmedArticle>`` into a small ``Citation`` and then
clear the element tree, so memory stays flat however large the file is.

This module only *reads*. It keeps the text as the XML gives it (no filtering, no Unicode clean-up), so
every cleaning rule lives in one place (``medrag.ingest.clean``) and can change without re-parsing.
"""

from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

# Inline tags that NLM uses as headings inside unstructured abstracts ("...species.<b>IMPORTANCE</b>During").
# We put spaces around them so words do not glue together. Other inline tags (<i>, <sup>, <sub>, MathML)
# sit inside words ("m<sup>3</sup>") and get no spaces.
_SPACED_TAGS = frozenset({"b", "u", "br", "p"})
_YEAR = re.compile(r"(1[89]\d\d|20\d\d)")


@dataclass(frozen=True)
class Section:
    """One part of an abstract. Unstructured abstracts have one section with no label."""

    label: str | None
    category: str | None
    """NLM's normalised label: BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS or UNASSIGNED."""
    text: str


@dataclass
class Citation:
    pmid: int
    version: int
    title: str
    sections: list[Section]
    journal: str | None
    journal_iso: str | None
    year: int | None
    languages: list[str]
    publication_types: list[str]
    mesh_terms: list[str]
    mesh_major: list[str]
    """MeSH headings marked as a main topic (``MajorTopicYN="Y"`` on the heading or a qualifier)."""
    keywords: list[str]
    doi: str | None
    pmcid: str | None
    status: str | None
    """MEDLINE, PubMed-not-MEDLINE, In-Data-Review, In-Process or Publisher."""
    date_revised: str | None
    comments_corrections: list[tuple[str, int | None]] = field(default_factory=list)
    """Links to other citations, e.g. ("RetractionIn", 41234567) or ("ErratumIn", 41234568)."""
    other_abstract_languages: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Deletion:
    """A ``<DeleteCitation>`` block from a daily update file: these PMIDs must be removed."""

    pmids: tuple[int, ...]


def _local(tag: str) -> str:
    """Tag name without a namespace: ``{http://www.w3.org/1998/Math/MathML}math`` -> ``math``."""
    return tag.rsplit("}", 1)[-1]


def element_text(elem: ET.Element | None) -> str:
    """All text inside ``elem``, with spaces around heading-like inline tags. Not normalised."""
    if elem is None:
        return ""
    parts: list[str] = []

    def walk(e: ET.Element) -> None:
        if e.text:
            parts.append(e.text)
        for child in e:
            spaced = _local(child.tag) in _SPACED_TAGS
            if spaced:
                parts.append(" ")
            walk(child)
            if spaced:
                parts.append(" ")
            if child.tail:
                parts.append(child.tail)

    walk(elem)
    return "".join(parts)


def _year(article: ET.Element) -> int | None:
    pub_date = article.find("Journal/JournalIssue/PubDate")
    if pub_date is not None:
        year = pub_date.findtext("Year")
        if year and year.strip().isdigit():
            return int(year)
        match = _YEAR.search(pub_date.findtext("MedlineDate") or "")
        if match:
            return int(match.group(1))
    year = article.findtext("ArticleDate/Year")
    return int(year) if year and year.strip().isdigit() else None


def _date(elem: ET.Element | None) -> str | None:
    if elem is None:
        return None
    y, m, d = (elem.findtext(k) for k in ("Year", "Month", "Day"))
    return f"{y}-{m}-{d}" if y and m and d else None


def _int(text: str | None) -> int | None:
    text = (text or "").strip()
    return int(text) if text.isdigit() else None


def _citation(node: ET.Element) -> Citation | None:
    mc = node.find("MedlineCitation")
    if mc is None:
        return None
    pmid_el = mc.find("PMID")
    pmid = _int(pmid_el.text if pmid_el is not None else None)
    if pmid is None:
        return None
    article = mc.find("Article")
    if article is None:
        return None

    sections = []
    for at in article.findall("Abstract/AbstractText"):
        text = element_text(at)
        if text.strip():
            sections.append(Section(at.get("Label"), at.get("NlmCategory"), text))

    mesh_terms, mesh_major = [], []
    for heading in mc.findall("MeshHeadingList/MeshHeading"):
        descriptor = heading.find("DescriptorName")
        if descriptor is None or not descriptor.text:
            continue
        mesh_terms.append(descriptor.text)
        major = descriptor.get("MajorTopicYN") == "Y" or any(
            q.get("MajorTopicYN") == "Y" for q in heading.findall("QualifierName")
        )
        if major:
            mesh_major.append(descriptor.text)

    ids = {
        el.get("IdType"): (el.text or "").strip()
        for el in node.findall("PubmedData/ArticleIdList/ArticleId")
    }
    doi = ids.get("doi")
    if not doi:
        for loc in article.findall("ELocationID"):
            if loc.get("EIdType") == "doi" and loc.text:
                doi = loc.text.strip()
                break

    return Citation(
        pmid=pmid,
        version=_int(pmid_el.get("Version")) or 1,  # type: ignore[union-attr]
        title=element_text(article.find("ArticleTitle"))
        or element_text(article.find("VernacularTitle")),
        sections=sections,
        journal=article.findtext("Journal/Title"),
        journal_iso=article.findtext("Journal/ISOAbbreviation"),
        year=_year(article),
        languages=[el.text for el in article.findall("Language") if el.text],
        publication_types=[
            el.text for el in article.findall("PublicationTypeList/PublicationType") if el.text
        ],
        mesh_terms=mesh_terms,
        mesh_major=mesh_major,
        keywords=[element_text(k).strip() for k in mc.findall("KeywordList/Keyword")],
        doi=doi or None,
        pmcid=ids.get("pmc") or None,
        status=mc.get("Status"),
        date_revised=_date(mc.find("DateRevised")),
        comments_corrections=[
            (cc.get("RefType") or "", _int(cc.findtext("PMID")))
            for cc in mc.findall("CommentsCorrectionsList/CommentsCorrections")
        ],
        other_abstract_languages=[oa.get("Language") or "" for oa in mc.findall("OtherAbstract")],
    )


def iter_pubmed(source: str | Path | IO[bytes]) -> Iterator[Citation | Deletion]:
    """Yield each citation (and each deletion block) in a PubMed XML file, in file order.

    ``source`` may be a ``.xml.gz`` path, a plain ``.xml`` path or an open binary stream. Book records
    (``<PubmedBookArticle>``) are skipped: they are chapters, not research papers.
    """
    if isinstance(source, str | Path):
        path = Path(source)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            yield from iter_pubmed(stream)  # type: ignore[arg-type]
        return

    root: ET.Element | None = None
    for event, elem in ET.iterparse(source, events=("start", "end")):
        if root is None:  # the first event is the start of <PubmedArticleSet>
            root = elem
            continue
        if event != "end":
            continue
        tag = elem.tag
        if tag == "PubmedArticle":
            citation = _citation(elem)
            if citation is not None:
                yield citation
        elif tag == "DeleteCitation":
            pmids = tuple(p for p in (_int(e.text) for e in elem.findall("PMID")) if p is not None)
            yield Deletion(pmids)
        elif tag != "PubmedBookArticle":
            continue
        # Drop everything read so far. Without this the tree keeps every article and memory grows
        # with the file.
        root.clear()
