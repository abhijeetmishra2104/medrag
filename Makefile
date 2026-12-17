.PHONY: install test lint fmt doctor qdrant-up qdrant-down eval-smoke eval-baseline

install:  ## create .venv with Python 3.12 and install the package plus dev tools
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

doctor:
	uv run medrag doctor

qdrant-up:  ## start the local Qdrant vector store (Docker)
	docker compose up -d qdrant

qdrant-down:
	docker compose stop qdrant

eval-smoke:  ## a few golden questions of every type, end to end (minutes; needs Qdrant and API keys)
	uv run medrag eval --config baseline_dense --smoke

eval-baseline:  ## the dense baseline on the test split; appends a row to docs/RESULTS.md when complete
	uv run medrag eval --config baseline_dense
