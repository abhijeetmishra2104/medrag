"""Prompt templates, stored as versioned YAML files in ``medrag/rag/prompts/``.

A template is never edited in place once results depend on it: a change gets a new file and a new id
(``answer_v1`` -> ``answer_v2``). Every trace records the template id and a short hash of the file, so a
result can always be tied to the exact words the model saw.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import yaml

from medrag.llm.base import Message
from medrag.rag.context import Passage

PROMPTS_PACKAGE = "medrag.rag.prompts"  # the folder of YAML files


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    output: Literal["text", "json"]
    system: str
    passage: str
    user: str
    sha: str
    """First 12 hex characters of the SHA-256 of the template file."""
    description: str = ""

    def format_passage(self, p: Passage) -> str:
        types = p.study_types
        return self.passage.format(
            number=p.number,
            title=p.title,
            journal=p.journal or "journal unknown",
            year=p.year or "year unknown",
            study_types=f"; {', '.join(types)}" if types else "",
            pmid=p.pmid,
            text=p.text,
        ).strip()

    def render(self, question: str, passages: list[Passage]) -> list[Message]:
        block = "\n\n".join(self.format_passage(p) for p in passages)
        user = self.user.format(question=question.strip(), passages=block).strip()
        return [
            {"role": "system", "content": self.system.strip()},
            {"role": "user", "content": user},
        ]


def parse_template(raw: str) -> PromptTemplate:
    data = yaml.safe_load(raw)
    missing = {"id", "system", "passage", "user"} - set(data)
    if missing:
        raise ValueError(f"prompt template is missing {sorted(missing)}")
    output = data.get("output", "text")
    if output not in ("text", "json"):
        raise ValueError(
            f"prompt template {data['id']}: output must be text or json, not {output!r}"
        )
    return PromptTemplate(
        id=str(data["id"]),
        output=output,
        system=str(data["system"]),
        passage=str(data["passage"]),
        user=str(data["user"]),
        sha=hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12],
        description=str(data.get("description", "")),
    )


def available_prompts() -> list[str]:
    files = resources.files(PROMPTS_PACKAGE).iterdir()
    return sorted(Path(f.name).stem for f in files if f.name.endswith(".yaml"))


def load_prompt(name: str) -> PromptTemplate:
    """Load a template by id (a packaged file) or by path to a ``.yaml`` file."""
    if name.endswith(".yaml"):
        raw = Path(name).read_text(encoding="utf-8")
    else:
        resource = resources.files(PROMPTS_PACKAGE) / f"{name}.yaml"
        if not resource.is_file():
            raise ValueError(
                f"unknown prompt {name!r}; available: {', '.join(available_prompts())}"
            )
        raw = resource.read_text(encoding="utf-8")
    template = parse_template(raw)
    if not name.endswith(".yaml") and template.id != name:
        raise ValueError(f"prompt file {name}.yaml declares id {template.id!r}")
    return template
