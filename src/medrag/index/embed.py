"""Embed chunks into vectors, shard by shard, so a long job can stop and resume.

The same code runs on the laptop (a small sample on Apple's MPS GPU) and in a Kaggle notebook (the full
corpus on a CUDA GPU):

    python -m medrag.index.embed --chunks data/chunks --out data/vectors/bge-base-en-v1.5 [--limit 2000]

This module imports only numpy, pyarrow, torch and sentence-transformers, so on Kaggle the package
wheel can be installed with ``--no-deps`` on top of the notebook's own libraries.

Output: one parquet file per chunk shard (``chunk_id``, ``point_id``, ``vector`` as 768 float32 values,
L2-normalised), a small JSON "done" file next to each, and ``manifest.json``. A shard whose done file
matches the input shard's SHA-256 and the model is skipped on the next run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from medrag.index.chunk import MANIFEST, embed_text, read_manifest
from medrag.logs import get_logger

log = get_logger(__name__)

EMBED_VERSION = 1
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def pick_device(preferred: str | None = None) -> str:
    """``cuda`` if there is an NVIDIA GPU, else ``mps`` on Apple silicon, else ``cpu``."""
    if preferred:
        return preferred
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    """A sentence-transformers model that turns passages and queries into unit-length vectors.

    Queries get ``query_prefix``; passages get nothing (bge's model card asks for exactly this). On
    CUDA the model runs in 16-bit floats, which is about twice as fast; vectors are stored as float32.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()  # no "Loading weights" bar in CLI output
        self.model_name = model_name
        self.device = pick_device(device)
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = max_length
        if self.device == "cuda":
            self.model.half()
        dim = self.model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"{model_name}: unknown embedding dimension")
        self.dim: int = dim

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        # sentence-transformers sorts texts by length before batching, so each batch pads little.
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_passages([self.query_prefix + q for q in queries], batch_size)


def vector_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("point_id", pa.int64(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


def model_slug(model_name: str) -> str:
    """``BAAI/bge-base-en-v1.5`` -> ``bge-base-en-v1.5`` (folder name for its vectors)."""
    return model_name.rstrip("/").split("/")[-1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class EmbedResult:
    out_dir: Path
    manifest: dict[str, object]
    embedded: int
    """Chunks embedded in this run (0 when everything was already done)."""
    seconds: float


def _done_path(out_dir: Path, shard: str) -> Path:
    return out_dir / shard.replace(".parquet", ".done.json")


def _is_done(out_dir: Path, shard: str, expect: dict[str, object]) -> bool:
    done = _done_path(out_dir, shard)
    if not done.exists() or not (out_dir / shard).exists():
        return False
    info = json.loads(done.read_text())
    return all(info.get(k) == v for k, v in expect.items())


def embed_chunks(
    chunks_dir: Path,
    out_dir: Path,
    embedder: Embedder,
    batch_size: int = 32,
    limit: int | None = None,
    resume_from: Path | None = None,
) -> EmbedResult:
    """Embed every chunk shard in ``chunks_dir`` that is not done yet. ``limit`` stops after N chunks."""
    start = time.perf_counter()
    cm = read_manifest(chunks_dir)
    if cm is None:
        raise FileNotFoundError(f"no chunk manifest in {chunks_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = cm["outputs"]
    assert isinstance(shards, list)

    if resume_from and resume_from.exists():
        # Kaggle: finished shards from an earlier (timed-out) run are attached as read-only input.
        for shard in shards:
            for name in (shard["path"], _done_path(Path(), shard["path"]).name):
                src = resume_from / name
                if src.exists() and not (out_dir / name).exists():
                    shutil.copy2(src, out_dir / name)

    schema = vector_schema(embedder.dim)
    outputs: list[dict[str, object]] = []
    remaining = limit
    embedded = 0
    for shard in shards:
        if remaining is not None and remaining <= 0:
            break
        name = str(shard["path"])
        want_rows = int(shard["rows"]) if remaining is None else min(int(shard["rows"]), remaining)
        expect = {
            "chunk_sha256": shard["sha256"],
            "model": embedder.model_name,
            "rows": want_rows,
            "version": EMBED_VERSION,
        }
        if _is_done(out_dir, name, expect):
            info = json.loads(_done_path(out_dir, name).read_text())
            log.info("embed.skip", extra={"fields": {"shard": name, "rows": want_rows}})
        else:
            t0 = time.perf_counter()
            table = pq.read_table(
                chunks_dir / name, columns=["chunk_id", "point_id", "title", "text"]
            )
            table = table.slice(0, want_rows)
            texts = [
                embed_text(t, x)
                for t, x in zip(table["title"].to_pylist(), table["text"].to_pylist(), strict=True)
            ]
            vecs = embedder.encode_passages(texts, batch_size)
            flat = pa.array(vecs.reshape(-1), type=pa.float32())
            out = pa.table(
                [
                    table["chunk_id"],
                    table["point_id"],
                    pa.FixedSizeListArray.from_arrays(flat, embedder.dim),
                ],
                schema=schema,
            )
            tmp = out_dir / (name + ".tmp")
            pq.write_table(out, tmp, compression="zstd", row_group_size=5_000)
            os.replace(tmp, out_dir / name)
            seconds = time.perf_counter() - t0
            info = {
                **expect,
                "sha256": _sha256(out_dir / name),
                "seconds": round(seconds, 2),
                "device": embedder.device,
            }
            _done_path(out_dir, name).write_text(json.dumps(info, indent=2) + "\n")
            embedded += want_rows
            log.info(
                "embed.shard",
                extra={
                    "fields": {
                        "shard": name,
                        "rows": want_rows,
                        "seconds": round(seconds, 1),
                        "chunks_per_s": round(want_rows / seconds, 1),
                    }
                },
            )
        outputs.append(
            {"path": name, "rows": want_rows, "sha256": info["sha256"], "seconds": info["seconds"]}
        )
        if remaining is not None:
            remaining -= want_rows

    total = sum(int(o["rows"]) for o in outputs)  # type: ignore[call-overload]
    manifest: dict[str, object] = {
        "name": "medrag-vectors",
        "version": EMBED_VERSION,
        "model": embedder.model_name,
        "dim": embedder.dim,
        "normalized": True,
        "query_prefix": embedder.query_prefix,
        "chunks_fingerprint": cm["fingerprint"],
        "chunks_total": cm["chunks"],
        "vectors": total,
        "complete": total == cm["chunks"],
        "limit": limit,
        "outputs": outputs,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return EmbedResult(out_dir, manifest, embedded, time.perf_counter() - start)


def read_vectors(vectors_dir: Path, batch_size: int = 5_000):  # -> Iterator[pa.RecordBatch]
    """Stream (chunk_id, point_id, vector) batches in manifest order."""
    m = read_manifest(vectors_dir)
    if m is None:
        raise FileNotFoundError(f"no vector manifest in {vectors_dir}; run the embedding job first")
    for shard in m["outputs"]:  # type: ignore[attr-defined]
        yield from pq.ParquetFile(vectors_dir / shard["path"]).iter_batches(batch_size=batch_size)


def vectors_as_numpy(batch: pa.RecordBatch, dim: int) -> np.ndarray:
    """The ``vector`` column of a batch as an (n, dim) float32 array, without copying."""
    col = batch.column("vector")
    return col.values.to_numpy(zero_copy_only=False).reshape(-1, dim)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Embed chunk shards into vector shards (resumable).")
    ap.add_argument("--chunks", type=Path, required=True, help="folder with the chunk manifest")
    ap.add_argument("--out", type=Path, required=True, help="output folder for vector shards")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N chunks")
    ap.add_argument("--resume-from", type=Path, default=None, help="copy finished shards from here")
    args = ap.parse_args(argv)

    from medrag.logs import configure_logging

    configure_logging("INFO")
    embedder = Embedder(args.model, args.device, args.query_prefix)
    print(f"model={args.model} dim={embedder.dim} device={embedder.device}", file=sys.stderr)
    r = embed_chunks(args.chunks, args.out, embedder, args.batch_size, args.limit, args.resume_from)
    m = r.manifest
    rate = r.embedded / r.seconds if r.seconds and r.embedded else 0.0
    print(
        f"{m['vectors']:,} of {m['chunks_total']:,} chunks have vectors in {args.out} "
        f"(embedded now: {r.embedded:,} in {r.seconds:.1f}s, {rate:.1f} chunks/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
