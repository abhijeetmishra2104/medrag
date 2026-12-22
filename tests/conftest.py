from __future__ import annotations

import os

import pytest


@pytest.fixture
def no_sleep() -> list[float]:
    """A sleep function that records waits instead of sleeping. Use as ``sleep=no_sleep.append``."""
    return []


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Tests never read the developer's real .env, keys or MEDRAG_* variables."""
    for var in (
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "MEDRAG_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)
    for var in [v for v in os.environ if v.startswith("MEDRAG_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
