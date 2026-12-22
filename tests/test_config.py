from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from medrag.config import load_settings


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_defaults_without_any_file(tmp_path: Path) -> None:
    s = load_settings(config_path=tmp_path / "missing.yaml", env_file=None)
    assert s.llm.provider == "groq"
    assert s.llm.fallback == "nvidia"
    assert s.llm.providers["groq"].tokens_per_minute == 8000
    assert s.groq_api_key is None


def test_yaml_overrides_defaults(tmp_path: Path) -> None:
    cfg = write(tmp_path / "c.yaml", "llm:\n  provider: ollama\n  max_tokens: 64\n")
    s = load_settings(config_path=cfg, env_file=None)
    assert s.llm.provider == "ollama"
    assert s.llm.max_tokens == 64
    assert s.llm.temperature == 0.0  # untouched values keep their defaults


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = write(tmp_path / "c.yaml", "llm:\n  provider: ollama\n")
    monkeypatch.setenv("MEDRAG_LLM__PROVIDER", "gemini")
    monkeypatch.setenv("MEDRAG_LLM__CACHE__ENABLED", "false")
    s = load_settings(config_path=cfg, env_file=None)
    assert s.llm.provider == "gemini"
    assert s.llm.cache.enabled is False


def test_dotenv_supplies_keys_under_their_usual_names(tmp_path: Path) -> None:
    env = write(tmp_path / ".env", "GROQ_API_KEY=gsk_test\nMEDRAG_LOG_LEVEL=DEBUG\n")
    s = load_settings(config_path=tmp_path / "missing.yaml", env_file=env)
    assert s.api_key_for("groq") == "gsk_test"
    assert s.api_key_for("ollama") is None  # needs no key
    assert s.log_level == "DEBUG"
    assert "gsk_test" not in repr(s)  # secrets are hidden when printed


def test_config_env_var_selects_yaml_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = write(tmp_path / "other.yaml", "log_level: WARNING\n")
    monkeypatch.setenv("MEDRAG_CONFIG", str(cfg))
    assert load_settings(env_file=None).log_level == "WARNING"


def test_unknown_provider_is_rejected(tmp_path: Path) -> None:
    cfg = write(tmp_path / "c.yaml", "llm:\n  provider: nope\n")
    with pytest.raises(ValidationError):
        load_settings(config_path=cfg, env_file=None)


def test_provider_without_entry_is_rejected(tmp_path: Path) -> None:
    cfg = write(
        tmp_path / "c.yaml",
        "llm:\n  provider: groq\n  fallback: null\n  providers:\n"
        "    ollama: {kind: ollama, base_url: 'http://x', model: m}\n",
    )
    with pytest.raises(ValidationError, match="no entry"):
        load_settings(config_path=cfg, env_file=None)


def test_committed_default_yaml_loads() -> None:
    repo_cfg = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    s = load_settings(config_path=repo_cfg, env_file=None)
    assert set(s.llm.providers) >= {"groq", "ollama"}
    assert s.llm.providers["ollama"].keep_alive == "5m"


@pytest.mark.parametrize("value", ["", "none", "null", "NULL"])
def test_fallback_can_be_turned_off_from_env(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEDRAG_LLM__FALLBACK", value)
    assert load_settings(config_path=tmp_path / "none.yaml", env_file=None).llm.fallback is None


def test_nvidia_key_is_read_for_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    s = load_settings(config_path=tmp_path / "missing.yaml", env_file=None)
    assert s.api_key_for("nvidia") == "nvapi-test"
    assert s.llm.providers["nvidia"].kind == "openai_compatible"


def test_multiple_groq_keys_are_collected_in_order_without_duplicates(tmp_path: Path) -> None:
    env = write(
        tmp_path / ".env",
        "GROQ_API_KEY=gsk_one\nGROQ_API_KEY_2=gsk_two\nGROQ_API_KEY_3=\n"
        "GROQ_API_KEY_4=gsk_three\nGROQ_API_KEYS=gsk_four, gsk_one\n",
    )
    s = load_settings(config_path=tmp_path / "missing.yaml", env_file=env)
    assert s.api_key_for("groq") == "gsk_one"
    assert s.api_keys_for("groq") == ["gsk_one", "gsk_two", "gsk_three", "gsk_four"]
    assert s.api_keys_for("ollama") == []
    assert "gsk_one" not in repr(s) and "gsk_two" not in repr(s)


def test_multiple_nvidia_keys_are_collected_for_the_fallback_and_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-one")
    monkeypatch.setenv("NVIDIA_API_KEY_2", "nvapi-two")
    monkeypatch.setenv("NVIDIA_API_KEYS", "nvapi-three,nvapi-one")
    s = load_settings(config_path=tmp_path / "missing.yaml", env_file=None)
    assert s.api_key_for("nvidia") == "nvapi-one"
    assert s.api_keys_for("nvidia") == ["nvapi-one", "nvapi-two", "nvapi-three"]
