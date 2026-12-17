"""Prompt files for the question writer and the LLM judge (``medrag/eval/prompts/*.yaml``).

Same rule as the answer prompts: a file is never edited once results depend on it. A change is a new
file with a new id (``judge_correctness_v1`` -> ``_v2``), and every label or score records the prompt id
and a hash of the file. Placeholders use ``$name`` (``string.Template``), so JSON examples in the
prompts need no brace escaping.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources
from string import Template

import yaml

from medrag.llm.base import Message

PACKAGE = "medrag.eval.prompts"


@dataclass(frozen=True)
class EvalPrompt:
    id: str
    system: str
    user: str
    sha: str
    description: str = ""

    def render(self, **fields: object) -> list[Message]:
        """Fill ``$name`` placeholders. A missing field raises ``KeyError``."""
        values = {k: str(v) for k, v in fields.items()}
        return [
            {"role": "system", "content": Template(self.system.strip()).substitute(values)},
            {"role": "user", "content": Template(self.user.strip()).substitute(values)},
        ]


def load_eval_prompt(name: str) -> EvalPrompt:
    resource = resources.files(PACKAGE) / f"{name}.yaml"
    if not resource.is_file():
        raise ValueError(f"unknown evaluation prompt {name!r}")
    raw = resource.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    if data.get("id") != name:
        raise ValueError(f"prompt file {name}.yaml declares id {data.get('id')!r}")
    return EvalPrompt(
        id=name,
        system=str(data["system"]),
        user=str(data["user"]),
        sha=hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12],
        description=str(data.get("description", "")),
    )
