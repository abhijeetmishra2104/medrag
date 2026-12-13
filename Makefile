.PHONY: install test lint fmt doctor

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
