#!/usr/bin/env bash
# Build the index under several settings, one collection at a time in a fresh Qdrant container, and run
# the recall/latency sweep on each. Results are appended to data/bench/sweeps.jsonl; build times and
# Qdrant memory go to data/bench/configs.log. Needs data/bench/queries.npy (bench_index.py truth).
# Leaves only the configured collection (medrag_chunks) behind at the end.
#
# Usage: bash scripts/bench_index_configs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=data/bench/configs.log
EFS=16,32,64,128,256

drop_all() {
  uv run python -c "
from medrag.index.store import connect
c = connect()
for col in c.get_collections().collections:
    c.delete_collection(col.name)"
}

restart() {
  docker restart medrag-qdrant >/dev/null
  until curl -sf localhost:6333/readyz >/dev/null; do sleep 1; done
}

run() {  # name label quantization m ef_construct modes
  local name=$1 label=$2 quant=$3 m=$4 efc=$5 modes=$6
  drop_all
  local out
  out=$(MEDRAG_INDEX__COLLECTION=$name MEDRAG_INDEX__QUANTIZATION=$quant MEDRAG_INDEX__HNSW_M=$m \
        MEDRAG_INDEX__HNSW_EF_CONSTRUCT=$efc uv run medrag index)
  out=${out%%$'\n'*}  # first line only (piping into `head` would kill the command with SIGPIPE)
  restart
  echo "$label | $out | after restart: $(docker stats --no-stream --format '{{.MemUsage}}' medrag-qdrant)" >> "$LOG"
  uv run python scripts/bench_index.py sweep --collection "$name" --label "$label" --ef "$EFS" \
    --modes "$modes" 2> >(grep -vi warning >&2)
}

run exp_int8 "m16 efc100 int8" scalar 16 100 rescore,no-rescore
run exp_none "m16 efc100 none" none 16 100 full
run exp_binary "m16 efc100 binary" binary 16 100 rescore-x1,rescore,rescore-x4,no-rescore
run exp_m32 "m32 efc200 int8" scalar 32 200 rescore
run exp_m8 "m8 efc64 int8" scalar 8 64 rescore
drop_all
uv run medrag index | tail -2
