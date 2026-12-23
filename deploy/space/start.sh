#!/bin/sh
# Start-up on the Space. The web server opens its port at once and shows "waking up" while, in the
# background, the index files are fetched and Qdrant restores its snapshot; the service finishes loading
# when the store answers (MEDRAG_SERVE__START_WAIT_S).
set -eu
DATA="${MEDRAG_DATA:-/data}"
COLLECTION="${MEDRAG_INDEX__COLLECTION:-medrag_chunks}"
mkdir -p /tmp/medrag /tmp/qdrant

(
  if [ ! -f "$DATA/index.snapshot" ]; then
    echo "start: fetching the index from ${MEDRAG_DATA_REPO:?set MEDRAG_DATA_REPO}"
    python -c "import os; from huggingface_hub import snapshot_download; \
snapshot_download(os.environ['MEDRAG_DATA_REPO'], repo_type='dataset', local_dir=os.environ.get('MEDRAG_DATA', '/data'), \
token=os.environ.get('HF_TOKEN'))"
  fi
  echo "start: restoring the Qdrant snapshot into $COLLECTION"
  cd /tmp/qdrant && exec qdrant --snapshot "$DATA/index.snapshot:$COLLECTION" --force-snapshot
) &

exec medrag serve --host 0.0.0.0 --port "${PORT:-7860}"
