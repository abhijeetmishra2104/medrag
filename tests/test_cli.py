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


def _fake_build_pipeline(script: list[str]):
    """A ``build_pipeline`` replacement wired to fakes, for the ``ask`` command."""
    from medrag.llm.client import LLMClient
    from medrag.rag import RAGPipeline, load_prompt
    from tests.fakes import FakeProvider, FakeRetriever, chunk

    def build(settings, *, provider=None, prompt=None, device=None, config=None, **_):
        retriever = FakeRetriever([chunk(111, 0.9), chunk(222, 0.8)])
        return RAGPipeline(
            retriever, LLMClient(FakeProvider(script)), load_prompt(prompt or "answer_v1"), config
        )

    return build


def test_ask_prints_answer_cited_sources_and_disclaimer(monkeypatch) -> None:
    import medrag.rag

    monkeypatch.setattr(medrag.rag, "build_pipeline", _fake_build_pipeline(["It helps [2]."]))
    result = runner.invoke(app, ["ask", "Does it help?"])
    assert result.exit_code == 0
    assert "It helps [2]." in result.stdout
    assert "Title of paper 222" in result.stdout and "Title of paper 111" not in result.stdout
    assert "https://pubmed.ncbi.nlm.nih.gov/222/" in result.stdout
    assert "1 valid" in result.stdout
    assert "not medical advice" in result.output


def test_ask_shows_failed_citation_check_and_json(monkeypatch) -> None:
    import json

    import medrag.rag

    monkeypatch.setattr(medrag.rag, "build_pipeline", _fake_build_pipeline(["Yes [5]."]))
    result = runner.invoke(app, ["ask", "Q?"])
    assert "Check failed: cites passages that do not exist: [5]" in result.stdout

    monkeypatch.setattr(medrag.rag, "build_pipeline", _fake_build_pipeline(["Yes [1]."]))
    result = runner.invoke(app, ["ask", "Q?", "--json"])
    record = json.loads(result.stdout)
    assert record["citations"] == [{"number": 1, "pmid": 111}]


def test_ask_refuses_personal_advice(monkeypatch) -> None:
    import medrag.rag

    monkeypatch.setattr(medrag.rag, "build_pipeline", _fake_build_pipeline([]))
    result = runner.invoke(app, ["ask", "Should I stop my statin?"])
    assert result.exit_code == 0
    assert "can't give personal medical advice" in result.stdout
