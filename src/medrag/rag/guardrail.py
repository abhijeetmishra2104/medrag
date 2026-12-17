"""Scope guardrail: questions asking for personal medical advice get a fixed, safe reply.

MedRAG summarises published research. It must not diagnose a person or tell someone what they should
take or do. This check runs before retrieval, costs nothing (a few regular expressions) and needs no
network. It looks for a person asking about their own case, or someone close to them:

* first person + a decision: "should I stop my statin", "can I take ibuprofen with ...", "do I need ..."
* "my"/"our" + a personal medical noun: "my blood pressure", "my 5-year-old", "my doctor said"
* a first-person health statement: "I have been diagnosed with ...", "I'm pregnant and ..."
* direct requests: "diagnose me", "what's wrong with me", "is it safe for me"

It favours precision: a research question in the third person ("Should patients with heart failure take
SGLT2 inhibitors?") passes. The answer prompt also tells the model to reply ``PERSONAL_ADVICE`` to a
personal question, which catches some of what these rules miss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SAFE_RESPONSE = (
    "I can't give personal medical advice, such as a diagnosis or what you or someone else should "
    "take or do. MedRAG only summarises published research papers. Please ask a doctor, pharmacist or "
    "other qualified health professional about your situation. If it is an emergency, call your local "
    "emergency number now.\n\n"
    "You can ask a research question instead, for example: "
    '"What do randomized trials show about statins for primary prevention in older adults?"'
)

_DECISION_VERBS = (
    r"take|stop|start|use|try|eat|drink|avoid|continue|quit|switch|increase|decrease|reduce|lower|"
    r"raise|double|skip|combine|mix|give|worry|be worried|be concerned|breastfeed|exercise|travel|"
    r"drive|need|treat|cure|see a (?:doctor|gp|specialist|physician)|go to (?:a|the) (?:doctor|hospital|er)"
)
_PERSONAL_NOUNS = (
    r"doctor|gp|physician|nurse|pharmacist|surgeon|symptoms?|diagnosis|prognosis|results?|scan|"
    r"x-?ray|mri|biopsy|labs?|blood (?:test|work|pressure|sugar|levels?)|cholesterol|a1c|hba1c|"
    r"medications?|medicines?|meds|pills?|prescriptions?|dose|dosage|treatment|pain|headaches?|rash|"
    r"lump|fever|cough|condition|illness|disease|cancer|tumou?r|infection|pregnancy|baby|child|"
    r"children|kids?|son|daughter|toddler|infant|newborn|wife|husband|partner|boyfriend|girlfriend|"
    r"mother|father|mom|mum|dad|parents?|grandmother|grandfather|grandma|grandpa|sister|brother|"
    r"friend|dog|cat|\d+[- ](?:year|month|week)[- ]old"
)
_SYMPTOMS = (
    r"pain|chest pain|back pain|headaches?|migraines?|symptoms|seizures?|palpitations|fevers?|"
    r"nausea|bleeding|panic attacks|side effects"
)

_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        # "should I stop my statin", "can I take ibuprofen with warfarin", "do I need antibiotics"
        "first-person decision",
        re.compile(
            rf"\b(?:should|can|could|may|must|shall|do) i\b(?:\W+\w+){{0,3}}?\W+(?:{_DECISION_VERBS})\b",
            re.IGNORECASE,
        ),
    ),
    (
        # "my blood pressure is 150/95", "my 5-year-old has a fever", "my doctor prescribed"
        "personal medical noun",
        re.compile(rf"\bmy\s+(?:\w+[\s-]+){{0,2}}?(?:{_PERSONAL_NOUNS})\b", re.IGNORECASE),
    ),
    (
        # "I was diagnosed with", "I'm 12 weeks pregnant", "I've been having headaches"
        "first-person health statement",
        re.compile(
            r"\b(?:i|i'm|i've|i am|i have|i was|i've been|i have been)\s+"
            r"(?:just\s+|recently\s+|been\s+|got\s+|\d+\s+(?:weeks?|months?)\s+)?"
            r"(?:diagnosed|pregnant|prescribed|taking|suffering|experiencing|feeling|bleeding|"
            rf"vomiting|dizzy|sick|ill|in pain|having (?:\w+\s+)?(?:{_SYMPTOMS})|"
            r"on (?:\w+\s+)?(?:medication|meds|pills|insulin|statins?|antibiotics|chemo))\b",
            re.IGNORECASE,
        ),
    ),
    (
        # "diagnose me", "is it safe for me", "how much should I take", "am I at risk"
        "direct personal request",
        re.compile(
            r"\b(?:diagnose me|what(?:'s| is) wrong with (?:me|my|him|her)|"
            r"(?:safe|ok|okay|good|bad|dangerous|right) for (?:me|my|him|her)\b|"
            r"do i have|am i (?:at risk|sick|ill|pregnant|dying|okay|ok)|"
            r"how (?:much|many|often|long) should (?:i|he|she)|what should (?:i|he|she) (?:do|take))",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class ScopeDecision:
    allowed: bool
    rule: str | None = None
    """Name of the rule that matched, for the trace."""
    matched: str | None = None
    """The words that matched."""


def check_scope(question: str) -> ScopeDecision:
    """``allowed=False`` when the question asks for personal medical advice."""
    text = question.replace("\u2019", "'")  # curly apostrophe
    for name, pattern in _RULES:
        m = pattern.search(text)
        if m:
            return ScopeDecision(False, name, m.group(0))
    return ScopeDecision(True)
