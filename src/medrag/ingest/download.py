"""Download PubMed files from the NLM server: resumable, checksum-verified, polite, streamed to disk.

Each ``pubmed26nXXXX.xml.gz`` file comes with a ``.md5`` file. A download is finished only when the MD5 of
the bytes on disk matches the published one; until then the bytes live in ``<name>.part``. If the
connection drops, the next run asks the server for the rest of the file (an HTTP ``Range`` request)
instead of starting again.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from medrag import __version__
from medrag.llm.base import RetryableError
from medrag.llm.retry import RateLimiter, RetryPolicy, call_with_retry
from medrag.logs import get_logger

log = get_logger(__name__)

USER_AGENT = f"medrag-ingest/{__version__}"
_MD5_LINE = re.compile(r"MD5\((?P<name>[^)]+)\)\s*=\s*(?P<md5>[0-9a-f]{32})")
_FILE_LINK = re.compile(r'href="(pubmed\d\dn\d{4}\.xml\.gz)"')
_CHUNK = 1 << 20  # 1 MiB


class DownloadError(Exception):
    """A file could not be downloaded or did not match its checksum."""


@dataclass(frozen=True)
class DownloadResult:
    name: str
    path: Path
    md5: str
    size: int
    fetched: bool
    """False when the file was already on disk and verified, so nothing was downloaded."""


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while block := fh.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def parse_md5_file(text: str, name: str) -> str:
    """Read NLM's ``MD5(pubmed26n0001.xml.gz)= <hex>`` line and check it names the file we expect."""
    match = _MD5_LINE.search(text)
    if not match or match.group("name") != name:
        raise DownloadError(f"unexpected checksum file for {name}: {text[:100]!r}")
    return match.group("md5")


def list_remote_files(html: str) -> list[str]:
    """File names in an NLM directory listing, sorted, e.g. ``["pubmed26n0001.xml.gz", ...]``."""
    return sorted(set(_FILE_LINK.findall(html)))


class PubMedDownloader:
    """Fetch files from one NLM directory (``.../pubmed/baseline/`` or ``.../pubmed/updatefiles/``).

    Politeness: one request at a time, at most ``requests_per_minute`` requests, and a plain User-Agent.
    """

    def __init__(
        self,
        base_url: str,
        dest_dir: Path,
        requests_per_minute: float = 30,
        retry: RetryPolicy | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.dest_dir = dest_dir
        self.retry = retry or RetryPolicy(max_attempts=5, base_delay_s=2.0, max_delay_s=60.0)
        self._sleep_kwargs: dict[str, Any] = {"sleep": sleep} if sleep else {}
        self.limiter = RateLimiter(requests_per_minute, burst=1, **self._sleep_kwargs)
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(60.0, connect=20.0),
            follow_redirects=True,
        )

    # -- small requests --------------------------------------------------------------------------

    def _get_text(self, url: str) -> str:
        def attempt() -> str:
            self.limiter.acquire()
            try:
                response = self.client.get(url)
            except httpx.TransportError as exc:
                raise RetryableError(f"network error for {url}: {exc}") from exc
            if response.status_code in (408, 429) or response.status_code >= 500:
                raise RetryableError(f"HTTP {response.status_code} for {url}")
            if response.status_code != 200:
                raise DownloadError(f"HTTP {response.status_code} for {url}")
            return response.text

        return call_with_retry(attempt, self.retry, label="download", **self._sleep_kwargs)

    def list_files(self) -> list[str]:
        return list_remote_files(self._get_text(self.base_url))

    def remote_md5(self, name: str) -> str:
        return parse_md5_file(self._get_text(self.base_url + name + ".md5"), name)

    # -- one file --------------------------------------------------------------------------------

    def _stream_to(self, url: str, part: Path) -> None:
        """Append the missing bytes of ``url`` to ``part``, resuming from its current size."""
        self.limiter.acquire()
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with self.client.stream("GET", url, headers=headers) as response:
                if response.status_code == 416:  # we already have every byte
                    return
                if response.status_code in (408, 429) or response.status_code >= 500:
                    raise RetryableError(f"HTTP {response.status_code} for {url}")
                if response.status_code not in (200, 206):
                    raise DownloadError(f"HTTP {response.status_code} for {url}")
                # 200 means the server ignored our Range header and is sending the whole file.
                mode = "ab" if response.status_code == 206 else "wb"
                if have:
                    log.info(
                        "download.resume",
                        extra={"fields": {"file": part.name, "from_bytes": have, "mode": mode}},
                    )
                with part.open(mode) as fh:
                    for block in response.iter_bytes(_CHUNK):
                        fh.write(block)
        except httpx.TransportError as exc:
            # Keep the partial file: the next attempt continues from where this one stopped.
            raise RetryableError(f"network error for {url}: {exc}") from exc

    def fetch(self, name: str) -> DownloadResult:
        """Make sure ``dest_dir/name`` exists and matches NLM's MD5. Downloads only what is missing."""
        self.dest_dir.mkdir(parents=True, exist_ok=True)
        target = self.dest_dir / name
        md5_path = self.dest_dir / (name + ".md5")
        # A saved checksum lets re-runs skip the network entirely.
        expected = (
            parse_md5_file(md5_path.read_text(), name)
            if md5_path.exists()
            else self.remote_md5(name)
        )

        if target.exists() and md5_of(target) == expected:
            md5_path.write_text(f"MD5({name})= {expected}\n")
            return DownloadResult(name, target, expected, target.stat().st_size, fetched=False)

        part = target.with_name(name + ".part")
        for check in range(2):  # a corrupt result is thrown away and downloaded once more
            call_with_retry(
                lambda: self._stream_to(self.base_url + name, part),
                self.retry,
                label="download",
                **self._sleep_kwargs,
            )
            actual = md5_of(part)
            if actual == expected:
                part.replace(target)  # atomic: the final name only ever holds a verified file
                md5_path.write_text(f"MD5({name})= {expected}\n")
                size = target.stat().st_size
                log.info("download.done", extra={"fields": {"file": name, "bytes": size}})
                return DownloadResult(name, target, expected, size, fetched=True)
            log.warning(
                "download.bad_checksum",
                extra={
                    "fields": {"file": name, "expected": expected, "actual": actual, "try": check}
                },
            )
            part.unlink()
        raise DownloadError(f"{name}: checksum still wrong after a fresh download")
