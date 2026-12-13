from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from medrag.ingest.download import (
    DownloadError,
    PubMedDownloader,
    list_remote_files,
    parse_md5_file,
)

NAME = "pubmed26n0001.xml.gz"
BODY = bytes(range(256)) * 4000  # 1,024,000 bytes
MD5 = hashlib.md5(BODY).hexdigest()


class FakeNLM:
    """A tiny stand-in for the NLM file server. Records every request it gets."""

    def __init__(self, body: bytes = BODY, md5: str = MD5) -> None:
        self.body = body
        self.md5 = md5
        self.requests: list[httpx.Request] = []
        self.fail_next: list[int] = []  # status codes to return before behaving normally
        self.ignore_range = False
        self.bodies: list[bytes] = []  # if set, each file request returns the next body

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_next:
            return httpx.Response(self.fail_next.pop(0))
        path = request.url.path
        if path.endswith(".md5"):
            return httpx.Response(200, text=f"MD5({NAME})= {self.md5}\n")
        if path.endswith("/baseline/"):
            return httpx.Response(
                200, text=f'<a href="{NAME}">{NAME}</a> <a href="{NAME}.md5">x</a>'
            )
        body = self.bodies.pop(0) if self.bodies else self.body
        range_header = request.headers.get("Range")
        if range_header and not self.ignore_range:
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            if start >= len(body):
                return httpx.Response(416)
            return httpx.Response(206, content=body[start:])
        return httpx.Response(200, content=body)

    def file_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path.endswith(".xml.gz")]


def _downloader(tmp_path: Path, server: FakeNLM, waits: list[float]) -> PubMedDownloader:
    return PubMedDownloader(
        "https://example.test/pubmed/baseline/",
        tmp_path / "raw",
        requests_per_minute=6000,
        client=httpx.Client(transport=httpx.MockTransport(server)),
        sleep=waits.append,
    )


def test_fetch_downloads_and_verifies(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    result = _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert result.fetched
    assert result.path.read_bytes() == BODY
    assert result.md5 == MD5
    assert (tmp_path / "raw" / f"{NAME}.md5").read_text().strip() == f"MD5({NAME})= {MD5}"
    assert not (tmp_path / "raw" / f"{NAME}.part").exists()


def test_second_fetch_makes_no_request(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    downloader = _downloader(tmp_path, server, no_sleep)
    downloader.fetch(NAME)
    before = len(server.requests)
    result = downloader.fetch(NAME)
    assert not result.fetched
    assert len(server.requests) == before


def test_resume_asks_only_for_the_missing_bytes(tmp_path: Path, no_sleep: list[float]) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"{NAME}.part").write_bytes(BODY[:300_000])
    server = FakeNLM()
    result = _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert result.path.read_bytes() == BODY
    (request,) = server.file_requests()
    assert request.headers["Range"] == "bytes=300000-"


def test_server_ignoring_range_restarts_the_file(tmp_path: Path, no_sleep: list[float]) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"{NAME}.part").write_bytes(b"stale bytes")
    server = FakeNLM()
    server.ignore_range = True
    result = _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert result.path.read_bytes() == BODY


def test_complete_part_file_is_just_verified(tmp_path: Path, no_sleep: list[float]) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"{NAME}.part").write_bytes(BODY)  # crashed after downloading, before renaming
    result = _downloader(tmp_path, FakeNLM(), no_sleep).fetch(NAME)
    assert result.path.read_bytes() == BODY


def test_bad_checksum_downloads_again(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    server.bodies = [b"corrupted" * 10, BODY]
    result = _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert result.path.read_bytes() == BODY
    assert len(server.file_requests()) == 2


def test_checksum_wrong_twice_is_an_error(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    server.bodies = [b"bad one", b"bad two"]
    with pytest.raises(DownloadError, match="checksum"):
        _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert not (tmp_path / "raw" / NAME).exists()


def test_server_errors_are_retried(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    server.fail_next = [503, 429]
    result = _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert result.path.read_bytes() == BODY
    assert len(no_sleep) >= 2  # waited before each retry


def test_not_found_is_not_retried(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    server.fail_next = [404]
    with pytest.raises(DownloadError, match="404"):
        _downloader(tmp_path, server, no_sleep).fetch(NAME)
    assert len(server.requests) == 1


def test_requests_identify_the_client(tmp_path: Path, no_sleep: list[float]) -> None:
    server = FakeNLM()
    downloader = PubMedDownloader(
        "https://example.test/pubmed/baseline/",
        tmp_path / "raw",
        client=None,
        sleep=no_sleep.append,
    )
    assert downloader.client.headers["User-Agent"].startswith("medrag-ingest/")
    downloader.client = httpx.Client(transport=httpx.MockTransport(server))
    assert downloader.list_files() == [NAME]


def test_parse_md5_file() -> None:
    assert parse_md5_file(f"MD5({NAME})= {MD5}\n", NAME) == MD5
    with pytest.raises(DownloadError):
        parse_md5_file(f"MD5(other.xml.gz)= {MD5}", NAME)


def test_list_remote_files_ignores_checksums_and_sorts() -> None:
    html = (
        '<a href="pubmed26n0002.xml.gz">a</a><a href="pubmed26n0002.xml.gz.md5">b</a>'
        '<a href="pubmed26n0001.xml.gz">c</a><a href="README.txt">d</a>'
    )
    assert list_remote_files(html) == ["pubmed26n0001.xml.gz", "pubmed26n0002.xml.gz"]
