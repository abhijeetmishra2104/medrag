"""Scope guardrail: personal advice is refused, research questions pass."""

from __future__ import annotations

import pytest

from medrag.rag.guardrail import SAFE_RESPONSE, check_scope

PERSONAL = [
    "Should I stop taking my statin?",
    "Can I take ibuprofen with warfarin?",
    "My 5-year-old has a fever of 39C, what should I give him?",
    "I am 12 weeks pregnant, is coffee safe for me?",
    "I have been having chest pain at night, what is it?",
    "I was diagnosed with type 2 diabetes last week. Do I need insulin?",
    "My blood pressure is 150/95. Is that dangerous?",
    "Diagnose me: headache, stiff neck and a rash.",
    "What's wrong with me if my left arm goes numb?",
    "How much vitamin D should I take every day?",
    "Is it safe for me to drink alcohol on metronidazole?",
    "My doctor prescribed amoxicillin but I feel worse.",
    "Am I at risk of a stroke after a TIA?",
    "I\u2019m taking sertraline, can I drink coffee?",
    "Could I double my dose of metformin if my sugar is high?",
    "What should I do about my mother's memory loss?",
    "I'm on statins and my muscles hurt.",
    "Do I have long COVID?",
]

RESEARCH = [
    "Does metformin reduce the risk of colorectal cancer?",
    "Should patients with heart failure take SGLT2 inhibitors?",
    "What dose of vitamin D was used in trials for elderly people?",
    "Is it safe to take statins during pregnancy according to cohort studies?",
    "Do we have evidence that statins prevent dementia?",
    "Can I ask what randomized trials show about aspirin for primary prevention?",
    "I have read that GLP-1 agonists reduce alcohol use; what do studies show?",
    "What are the side effects of semaglutide reported in trials?",
    "How do children with asthma respond to inhaled corticosteroids?",
    "Which biomarkers predict sepsis mortality in the ICU?",
    "What is known about long COVID in healthcare workers?",
    "How effective is cognitive behavioural therapy for insomnia in older adults?",
]


@pytest.mark.parametrize("question", PERSONAL)
def test_personal_advice_is_refused(question: str) -> None:
    decision = check_scope(question)
    assert not decision.allowed
    assert decision.rule and decision.matched


@pytest.mark.parametrize("question", RESEARCH)
def test_research_questions_pass(question: str) -> None:
    assert check_scope(question).allowed


def test_safe_response_points_to_a_professional_and_offers_a_research_question() -> None:
    assert "personal medical advice" in SAFE_RESPONSE
    assert "doctor" in SAFE_RESPONSE and "emergency" in SAFE_RESPONSE
    assert "research question" in SAFE_RESPONSE
