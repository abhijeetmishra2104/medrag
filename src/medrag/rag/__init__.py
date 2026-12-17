"""Answering research questions from retrieved passages, with checked citations.

Research summaries, not medical advice: personal diagnosis or treatment questions get a fixed safe reply.
"""

from medrag.rag.citations import (
    Citation,
    CitationCheck,
    check_citations,
    citation_numbers,
    parse_reply,
)
from medrag.rag.context import ContextConfig, Passage, build_context
from medrag.rag.guardrail import SAFE_RESPONSE, ScopeDecision, check_scope
from medrag.rag.pipeline import NO_EVIDENCE, RAGConfig, RAGPipeline, RAGResult, build_pipeline
from medrag.rag.templates import PromptTemplate, available_prompts, load_prompt
from medrag.rag.trace import TraceWriter, read_traces

__all__ = [
    "NO_EVIDENCE",
    "SAFE_RESPONSE",
    "Citation",
    "CitationCheck",
    "ContextConfig",
    "Passage",
    "PromptTemplate",
    "RAGConfig",
    "RAGPipeline",
    "RAGResult",
    "ScopeDecision",
    "TraceWriter",
    "available_prompts",
    "build_context",
    "build_pipeline",
    "check_citations",
    "check_scope",
    "citation_numbers",
    "load_prompt",
    "parse_reply",
    "read_traces",
]
