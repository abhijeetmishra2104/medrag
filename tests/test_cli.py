from __future__ import annotations

from typer.testing import CliRunner

from medrag import __version__
from medrag.cli import app
from medrag.doctor import Check, check_python

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_help_says_research_not_advice() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "not medical advice" in result.stdout


def test_doctor_exit_code_follows_failures(monkeypatch) -> None:
    import medrag.cli as cli

    monkeypatch.setattr(
        cli, "run_checks", lambda s, online: [Check("a", "ok", ""), Check("b", "warn", "")]
    )
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    monkeypatch.setattr(cli, "run_checks", lambda s, online: [Check("a", "fail", "broken")])
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "broken" in result.stdout


def test_llm_command_without_key_fails_cleanly() -> None:
    result = runner.invoke(app, ["llm", "hi"])
    assert result.exit_code == 1
    assert "GROQ_API_KEY" in result.output


def test_python_check_passes_on_this_interpreter() -> None:
    assert check_python().status == "ok"
