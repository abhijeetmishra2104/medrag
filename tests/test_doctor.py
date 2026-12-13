from __future__ import annotations

from pathlib import Path

from medrag.config import load_settings
from medrag.doctor import _uses_ollama, run_checks


def settings_from(tmp_path: Path, yaml_text: str):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml_text)
    return load_settings(config_path=cfg, env_file=None)


def test_ollama_is_not_checked_when_no_provider_uses_it(tmp_path: Path) -> None:
    settings = settings_from(tmp_path, "llm:\n  provider: groq\n  fallback: nvidia\n")
    assert not _uses_ollama(settings)
    assert "ollama" not in [c.name for c in run_checks(settings, online=False)]


def test_ollama_counts_as_used_when_it_is_the_fallback(tmp_path: Path) -> None:
    assert _uses_ollama(settings_from(tmp_path, "llm:\n  provider: groq\n  fallback: ollama\n"))
