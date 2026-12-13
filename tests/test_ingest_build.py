from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from medrag.config import IngestSettings
from medrag.ingest.build import DROP_RULES, SCHEMA, build_corpus, fingerprint, read_corpus
from medrag.ingest.download import DownloadResult

FIXTURES = Path(__file__).parent / "fixtures"
NEWER = "pubmed26n0003.xml.gz"
OLDER = "pubmed26n0002.xml.gz"


class FakeFetcher:
    """Serves the fixture XML files as if they had been downloaded. Counts calls."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.calls: list[str] = []
        folder.mkdir(parents=True, exist_ok=True)
        for name, fixture in ((NEWER, "pubmed_newer.xml"), (OLDER, "pubmed_older.xml")):
            with (FIXTURES / fixture).open("rb") as src, gzip.open(folder / name, "wb") as dst:
                shutil.copyfileobj(src, dst)

    def fetch(self, name: str) -> DownloadResult:
        self.calls.append(name)
        path = self.folder / name
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        return DownloadResult(name, path, md5, path.stat().st_size, fetched=False)


@pytest.fixture
def fetcher(tmp_path: Path) -> FakeFetcher:
    return FakeFetcher(tmp_path / "raw")


def _settings(**overrides: object) -> IngestSettings:
    return IngestSettings(files=[NEWER, OLDER], shard_rows=2, **overrides)


def _pmids(out: Path) -> list[int]:
    return [p for batch in read_corpus(out, ["pmid"]) for p in batch.column("pmid").to_pylist()]


def test_full_build(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    result = build_corpus(_settings(), out, fetcher)
    assert not result.up_to_date

    # Newest file first; within a file, file order. Each PMID once.
    assert _pmids(out) == [9000013, 9000014, 9000001, 9000002, 9000011]

    counts = result.manifest["counts"]
    assert counts == {
        "citations_read": 15,
        "dropped:deleted": 1,
        "dropped:older_version": 1,
        "dropped:no_abstract": 1,
        "dropped:notice": 1,
        "dropped:retracted_or_replaced": 1,
        "dropped:truncated": 1,
        "dropped:too_short": 1,
        "dropped:not_english": 1,
        "dropped:superseded_by_update": 1,
        "dropped:near_duplicate": 1,
        "documents": 5,
    }
    assert [k.removeprefix("dropped:") for k in counts if k.startswith("dropped:")] == list(
        DROP_RULES
    )
    assert result.manifest["near_duplicates"] == [
        {"dropped_pmid": 9000009, "kept_pmid": 9000001, "similarity": pytest.approx(0.9, abs=0.1)}
    ]


def test_latest_version_wins(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    build_corpus(_settings(), out, fetcher)
    rows = {r["pmid"]: r for batch in read_corpus(out) for r in batch.to_pylist()}
    assert rows[9000013]["title"] == "Vitamin D in children: winter and summer levels."
    assert rows[9000013]["mesh_terms"] == ["Vitamin D"]
    assert rows[9000013]["source_file"] == NEWER
    assert rows[9000014]["version"] == 2


def test_shards_schema_and_manifest(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    manifest = build_corpus(_settings(), out, fetcher).manifest
    outputs = manifest["outputs"]
    assert [o["path"] for o in outputs] == [
        "part-00000.parquet",
        "part-00001.parquet",
        "part-00002.parquet",
    ]
    assert [o["rows"] for o in outputs] == [2, 2, 1]
    for o in outputs:
        path = out / o["path"]
        assert pq.read_schema(path).equals(SCHEMA)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == o["sha256"]
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["documents"] == 5
    assert on_disk["source"]["files"][0]["name"] == NEWER
    assert on_disk["source"]["files"][1]["citations"] == 13
    assert on_disk["years"] == {"2025": 4, "2026": 1}
    assert sorted(p.name for p in out.iterdir()) == [
        "manifest.json",
        "part-00000.parquet",
        "part-00001.parquet",
        "part-00002.parquet",
    ]
    assert not list(tmp_path.glob(".corpus.*"))  # no temporary folders left behind


def test_document_row_content(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    build_corpus(_settings(), out, fetcher)
    row = next(r for b in read_corpus(out) for r in b.to_pylist() if r["pmid"] == 9000001)
    assert row["sections"][1] == {
        "label": "METHODS",
        "category": "METHODS",
        "text": "We randomly assigned 200 adults aged 65 years or more to a daily walking program "
        "or to usual care for twelve weeks.",
    }
    assert row["abstract"].startswith("BACKGROUND: High blood pressure")
    assert str(row["date_revised"]) == "2025-06-02"
    assert row["has_erratum"] is True
    assert row["year"] == 2025
    assert row["pmcid"] == "PMC100001"


def test_rerun_changes_nothing(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    build_corpus(_settings(), out, fetcher)
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    fetcher.calls.clear()

    result = build_corpus(_settings(), out, fetcher)
    assert result.up_to_date
    assert fetcher.calls == []  # not even a download check
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()} == before


def test_forced_rebuild_is_byte_identical(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    first = build_corpus(_settings(), out, fetcher).manifest["outputs"]
    second = build_corpus(_settings(), out, fetcher, force=True).manifest["outputs"]
    assert first == second


def test_changed_settings_or_damaged_output_rebuild(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    build_corpus(_settings(), out, fetcher)
    changed = build_corpus(_settings(min_words=40), out, fetcher)
    assert not changed.up_to_date

    (out / "part-00000.parquet").write_bytes(b"damaged")
    assert not build_corpus(_settings(min_words=40), out, fetcher).up_to_date
    assert build_corpus(_settings(min_words=40), out, fetcher).up_to_date


def test_limit_stops_early(tmp_path: Path, fetcher: FakeFetcher) -> None:
    out = tmp_path / "corpus"
    # The newer file alone gives 2 documents, so a limit of 2 never opens the older file.
    result = build_corpus(_settings(), out, fetcher, limit=2)
    assert _pmids(out) == [9000013, 9000014]
    assert fetcher.calls == [NEWER]
    assert result.manifest["counts"]["dropped:over_limit"] == 0

    result = build_corpus(_settings(), out, fetcher, limit=3)
    assert _pmids(out) == [9000013, 9000014, 9000001]
    assert result.manifest["counts"]["dropped:over_limit"] == 2
    assert result.manifest["limit"] == 3


def test_fingerprint_ignores_politeness_settings() -> None:
    assert fingerprint(_settings(), None) == fingerprint(_settings(requests_per_minute=5), None)
    assert fingerprint(_settings(), None) != fingerprint(_settings(), 10)
    assert fingerprint(_settings(), None) != fingerprint(
        _settings(near_duplicate_threshold=0.9), None
    )


def test_cli_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetcher: FakeFetcher) -> None:
    import medrag.cli as cli

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text(
        f"data_dir: {tmp_path / 'data'}\ningest:\n  files: [{NEWER}, {OLDER}]\n"
    )
    monkeypatch.setattr(cli, "PubMedDownloader", lambda *a, **k: fetcher)
    runner = CliRunner()
    first = runner.invoke(cli.app, ["ingest"])
    assert first.exit_code == 0, first.output
    assert "Wrote 5 documents" in first.stdout
    assert "dropped:near_duplicate" in first.stdout
    second = runner.invoke(cli.app, ["ingest"])
    assert "up to date (5 documents)" in second.stdout
    assert (tmp_path / "data" / "corpus" / "manifest.json").exists()


def test_candidate_signatures_span_blocks() -> None:
    import numpy as np

    from medrag.ingest.build import _BLOCK_ROWS, _Candidates

    cands = _Candidates()
    assert cands.signatures().shape == (0, 128)
    n = _BLOCK_ROWS + 5
    for i in range(n):
        cands.add(i, np.full(128, i, dtype=np.uint32), [i + 1] if i == 3 else [])
    sigs = cands.signatures()
    assert sigs.shape == (n, 128)
    assert sigs[-1, 0] == n - 1
    assert len(cands.blocks) == 2
    assert cands.update_in == {3: [4]}
