"""Tool abstraction and RULE-BASED tool selection.

The flowchart shows explicit 'Tool Selection' decision points. This module
implements that routing layer using fast heuristics instead of LLM calls.

Selection logic:
  Planning phase:
    → Always hybrid_search (best general-purpose)
  Retrieval phase, iteration 1:
    → Query contains SC codes / model numbers / exact terms → keyword_search
    → Query is conceptual / natural language → semantic_search
    → Default → hybrid_search
    → Always entity_extractor
  Retrieval phase, iteration 2+:
    → query_rewriter (inject entities from prior pass)
    → Flip search mode (if hybrid→keyword, if keyword→semantic, etc.)
  Synthesis phase:
    → summarizer + verifier
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
#  Tool Definitions
# ──────────────────────────────────────────────

class ToolName(str, Enum):
    SEMANTIC_SEARCH = "semantic_search"
    KEYWORD_SEARCH = "keyword_search"
    HYBRID_SEARCH = "hybrid_search"
    QUERY_REWRITER = "query_rewriter"
    ENTITY_EXTRACTOR = "entity_extractor"
    SUMMARIZER = "summarizer"
    VERIFIER = "verifier"


class ToolSpec(BaseModel):
    """Describes a tool the agent can select."""
    name: ToolName
    description: str
    use_when: str


# ── Global Tool Registry (kept for documentation / flowchart compliance) ──

TOOL_REGISTRY: list[ToolSpec] = [
    ToolSpec(
        name=ToolName.HYBRID_SEARCH,
        description="FAISS (semantic) + BM25 (keyword) with RRF fusion + optional cross-encoder reranking.",
        use_when="Default for most queries. Combines meaning-based and exact-match search.",
    ),
    ToolSpec(
        name=ToolName.SEMANTIC_SEARCH,
        description="Dense vector search using FAISS only.",
        use_when="Conceptual queries, natural language descriptions, or when keyword search returned noise.",
    ),
    ToolSpec(
        name=ToolName.KEYWORD_SEARCH,
        description="Sparse BM25 keyword search only.",
        use_when="Exact error codes (SC-542), model numbers (IM C3000), property names, CLI commands.",
    ),
    ToolSpec(
        name=ToolName.QUERY_REWRITER,
        description="Rewrites the search query using extracted entities from prior retrieval.",
        use_when="When previous retrieval returned insufficient evidence.",
    ),
    ToolSpec(
        name=ToolName.ENTITY_EXTRACTOR,
        description="Regex-based extraction of SC codes, model numbers, versions, settings, commands.",
        use_when="After every retrieval pass to identify entities for query refinement.",
    ),
    ToolSpec(
        name=ToolName.SUMMARIZER,
        description="Synthesizes a step-by-step answer from evidence with inline citations.",
        use_when="When sufficient evidence has been gathered.",
    ),
    ToolSpec(
        name=ToolName.VERIFIER,
        description="Cross-checks drafted answer against raw source chunks.",
        use_when="After synthesis to validate claims.",
    ),
]


# ──────────────────────────────────────────────
#  Query Analysis Heuristics
# ──────────────────────────────────────────────

# Patterns that indicate keyword search is better
_EXACT_PATTERNS = [
    re.compile(r"SC[-\s]?\d{3,4}", re.IGNORECASE),          # SC codes: SC-542, SC 670
    re.compile(r"(IM|Pro|MP)\s*C?\d{3,5}", re.IGNORECASE),  # Model numbers: IM C3000, Pro C5300
    re.compile(r"error\s+\d{3,}", re.IGNORECASE),            # Error codes
    re.compile(r"\b\d{1,3}\.\d{1,3}\.\d", re.IGNORECASE),   # Version numbers
    re.compile(r"(property|setting|parameter)\s*[:=]", re.IGNORECASE),  # Property names
    re.compile(r"(rpd|mfp|fusionpro|processdir)", re.IGNORECASE),       # Product acronyms
]

# Patterns that indicate conceptual/semantic query
_CONCEPTUAL_SIGNALS = [
    "how do i", "how to", "what is the best", "explain", "why does",
    "difference between", "troubleshoot", "steps to", "guide",
    "recommended", "should i", "what happens when",
]


def _classify_query(query: str) -> str:
    """Classify query into search mode: 'keyword', 'semantic', or 'hybrid'.

    Returns the search strategy that best matches the query type.
    """
    query_lower = query.lower()

    # Check for exact patterns → keyword search
    exact_matches = sum(1 for p in _EXACT_PATTERNS if p.search(query))
    if exact_matches >= 2:
        return "keyword"

    # Check for conceptual signals → semantic search
    conceptual_matches = sum(1 for s in _CONCEPTUAL_SIGNALS if s in query_lower)
    if conceptual_matches >= 1 and exact_matches == 0:
        return "semantic"

    # Mixed or ambiguous → hybrid
    return "hybrid"


# ──────────────────────────────────────────────
#  Rule-Based Tool Selection (zero LLM calls)
# ──────────────────────────────────────────────

def select_tools(
    phase: str,
    query: str,
    sub_questions: list[str],
    evidence_summary: str,
    iteration: int,
    max_iterations: int,
    previous_tools: list[str],
    **kwargs: Any,  # Accept extra kwargs for backward compat (e.g., llm=)
) -> tuple[list[ToolName], str]:
    """Select tools using fast heuristics. Zero LLM calls.

    Maintains the same interface as the original LLM-based selector
    so the pipeline doesn't need to change its calling code.
    """
    match phase:
        case "planning":
            return _select_planning(query)
        case "decomposition":
            return _select_decomposition(query, sub_questions)
        case "retrieval":
            return _select_retrieval(query, iteration, evidence_summary, previous_tools)
        case "synthesis":
            return _select_synthesis()
        case _:
            return [ToolName.HYBRID_SEARCH], f"Unknown phase '{phase}', defaulting to hybrid."


def _select_planning(query: str) -> tuple[list[ToolName], str]:
    """Planning phase: analyze query and decide initial search strategy."""
    mode = _classify_query(query)

    match mode:
        case "keyword":
            tools = [ToolName.KEYWORD_SEARCH, ToolName.ENTITY_EXTRACTOR]
            reason = "Query contains exact codes/model numbers → keyword search preferred."
        case "semantic":
            tools = [ToolName.SEMANTIC_SEARCH, ToolName.ENTITY_EXTRACTOR]
            reason = "Conceptual/how-to query → semantic search preferred."
        case _:
            tools = [ToolName.HYBRID_SEARCH, ToolName.ENTITY_EXTRACTOR]
            reason = "Mixed query → hybrid search (FAISS + BM25 + RRF)."

    logger.info(f"Tool selection [planning]: {[t.value for t in tools]} — {reason}")
    return tools, reason


def _select_decomposition(
    query: str,
    sub_questions: list[str],
) -> tuple[list[ToolName], str]:
    """Post-decomposition: decide search strategy per sub-question type.

    Maps to flowchart box 2: 'Tool Selection / (Semantic Search)'.
    Evaluates sub-questions to pick the best mix of search strategies.
    """
    # Classify each sub-question
    modes: list[str] = [_classify_query(sq) for sq in sub_questions] if sub_questions else ["hybrid"]

    has_keyword = "keyword" in modes
    has_semantic = "semantic" in modes

    if has_keyword and has_semantic:
        tools = [ToolName.HYBRID_SEARCH, ToolName.ENTITY_EXTRACTOR]
        reason = f"Sub-questions need both exact and conceptual search → hybrid. ({len(sub_questions)} sub-Qs)"
    elif has_keyword:
        tools = [ToolName.KEYWORD_SEARCH, ToolName.ENTITY_EXTRACTOR]
        reason = f"All sub-questions target exact terms → keyword search. ({len(sub_questions)} sub-Qs)"
    elif has_semantic:
        tools = [ToolName.SEMANTIC_SEARCH, ToolName.ENTITY_EXTRACTOR]
        reason = f"All sub-questions are conceptual → semantic search. ({len(sub_questions)} sub-Qs)"
    else:
        tools = [ToolName.HYBRID_SEARCH, ToolName.ENTITY_EXTRACTOR]
        reason = f"Default → hybrid search. ({len(sub_questions)} sub-Qs)"

    logger.info(f"Tool selection [decomposition]: {[t.value for t in tools]} — {reason}")
    return tools, reason


def _select_retrieval(
    query: str,
    iteration: int,
    evidence_summary: str,
    previous_tools: list[str],
) -> tuple[list[ToolName], str]:
    """Retrieval phase: adapt strategy based on iteration and prior results."""

    if iteration <= 1:
        # First pass: use the mode from planning
        mode = _classify_query(query)
        match mode:
            case "keyword":
                tools = [ToolName.KEYWORD_SEARCH, ToolName.ENTITY_EXTRACTOR]
                reason = "Iteration 1: keyword search for exact terms."
            case "semantic":
                tools = [ToolName.SEMANTIC_SEARCH, ToolName.ENTITY_EXTRACTOR]
                reason = "Iteration 1: semantic search for conceptual query."
            case _:
                tools = [ToolName.HYBRID_SEARCH, ToolName.ENTITY_EXTRACTOR]
                reason = "Iteration 1: hybrid search."
    else:
        # Iteration 2+: rewrite query with entities, then flip search mode
        prev_mode = "hybrid"
        for prev in previous_tools:
            if "keyword" in prev:
                prev_mode = "keyword"
            elif "semantic" in prev:
                prev_mode = "semantic"

        # Flip strategy: if keyword didn't work, try semantic, and vice versa
        match prev_mode:
            case "keyword":
                search_tool = ToolName.SEMANTIC_SEARCH
                flip_reason = "keyword→semantic"
            case "semantic":
                search_tool = ToolName.KEYWORD_SEARCH
                flip_reason = "semantic→keyword"
            case _:
                search_tool = ToolName.KEYWORD_SEARCH
                flip_reason = "hybrid→keyword (more targeted)"

        tools = [ToolName.QUERY_REWRITER, search_tool, ToolName.ENTITY_EXTRACTOR]
        reason = f"Iteration {iteration}: rewrite + flip ({flip_reason}) for better coverage."

    logger.info(f"Tool selection [retrieval]: {[t.value for t in tools]} — {reason}")
    return tools, reason


def _select_synthesis() -> tuple[list[ToolName], str]:
    """Synthesis phase: always summarizer + verifier."""
    tools = [ToolName.SUMMARIZER, ToolName.VERIFIER]
    reason = "Evidence gathered → synthesize and verify."
    logger.info(f"Tool selection [synthesis]: {[t.value for t in tools]} — {reason}")
    return tools, reason
