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
        "GROQ_API_KEYS",
        "GROQ_API_KEY_2",
        "GROQ_API_KEY_3",
        "GROQ_API_KEY_4",
        "GROQ_API_KEY_5",
        "GROQ_API_KEY_6",
        "GROQ_API_KEY_7",
        "GROQ_API_KEY_8",
        "GROQ_API_KEY_9",
        "GROQ_API_KEY_10",
        "NVIDIA_API_KEY",
        "NVIDIA_API_KEYS",
        "NVIDIA_API_KEY_2",
        "NVIDIA_API_KEY_3",
        "NVIDIA_API_KEY_4",
        "NVIDIA_API_KEY_5",
        "NVIDIA_API_KEY_6",
        "NVIDIA_API_KEY_7",
        "NVIDIA_API_KEY_8",
        "NVIDIA_API_KEY_9",
        "NVIDIA_API_KEY_10",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "MEDRAG_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)
    for var in [v for v in os.environ if v.startswith("MEDRAG_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
