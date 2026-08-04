"""Evaluation models and metric definitions."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    """A single evaluation test case."""
    id: int
    question: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_documents: list[str] = Field(default_factory=list)
    category: str = "general"  # general, software, hardware, configuration


class RetrievalMetrics(BaseModel):
    """Metrics for the retrieval component."""
    total_chunks_retrieved: int = 0
    unique_documents_hit: int = 0
    keyword_hit_rate: float = 0.0  # % of expected keywords found in retrieved chunks
    document_hit_rate: float = 0.0  # % of expected documents found in retrieved chunks
    avg_chunk_score: float = 0.0
    retrieval_mode_used: str = ""


class CitationMetrics(BaseModel):
    """Metrics for citation quality."""
    total_citations: int = 0
    citations_with_document: int = 0
    citations_with_section: int = 0
    citations_with_page: int = 0
    citation_completeness: float = 0.0  # % of citations that are fully formed


class AnswerMetrics(BaseModel):
    """Metrics for answer quality."""
    answer_length: int = 0
    confidence_score: float = 0.0
    is_fallback: bool = False
    verification_passed: bool = False
    iterations_used: int = 0
    sub_questions_generated: int = 0
    sub_questions_answered: int = 0


class SingleEvalResult(BaseModel):
    """Complete evaluation result for a single test case."""
    test_case: TestCase
    answer: str = ""
    enhanced_query: str = ""
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    citations: CitationMetrics = Field(default_factory=CitationMetrics)
    answer_quality: AnswerMetrics = Field(default_factory=AnswerMetrics)
    reasoning_step_count: int = 0
    total_time_seconds: float = 0.0
    error: str | None = None


class EvalSummary(BaseModel):
    """Aggregate metrics across all test cases."""
    total_cases: int = 0
    successful_cases: int = 0
    fallback_cases: int = 0
    error_cases: int = 0
    avg_confidence: float = 0.0
    avg_retrieval_keyword_hit: float = 0.0
    avg_retrieval_doc_hit: float = 0.0
    avg_citation_completeness: float = 0.0
    avg_iterations: float = 0.0
    avg_time_seconds: float = 0.0
    avg_chunks_retrieved: float = 0.0
    verification_pass_rate: float = 0.0
