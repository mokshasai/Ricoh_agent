"""Pydantic models for chunks, agent state, and API contracts."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
#  Document & Chunk Models
# ──────────────────────────────────────────────

class DocumentMetadata(BaseModel):
    """Metadata preserved from the original document."""
    document_name: str
    source_path: str
    file_type: str  # pdf, html, docx
    total_pages: int | None = None


class ChunkMetadata(BaseModel):
    """Metadata attached to every single text chunk."""
    document_name: str
    section_heading: str = "Unknown Section"
    page_number: int | None = None
    chunk_index: int = 0
    source_path: str = ""
    file_type: str = ""


class TextChunk(BaseModel):
    """A single indexed text chunk with its metadata."""
    chunk_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    text: str
    metadata: ChunkMetadata
    # populated at search time
    score: float = 0.0

    def citation_tag(self) -> str:
        page = f", Page: {self.metadata.page_number}" if self.metadata.page_number else ""
        return (
            f"[Source: {self.metadata.document_name}, "
            f"Section: {self.metadata.section_heading}{page}]"
        )


# ──────────────────────────────────────────────
#  Agent State Machine Models
# ──────────────────────────────────────────────

class PipelineStep(str, Enum):
    QUERY_ENHANCEMENT = "query_enhancement"
    DECOMPOSITION = "decomposition"
    RETRIEVAL = "retrieval"
    ANALYSIS = "analysis"
    REFINEMENT = "refinement"
    SYNTHESIS = "synthesis"
    VERIFICATION = "verification"
    FINAL_OUTPUT = "final_output"
    HARD_FALLBACK = "hard_fallback"


class ReasoningTrace(BaseModel):
    """A single logged reasoning event."""
    step: PipelineStep
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


class SubQuestion(BaseModel):
    """A decomposed sub-question."""
    question: str
    focus: str = ""  # e.g. "hardware", "software", "error_code"
    answered: bool = False
    evidence: list[TextChunk] = Field(default_factory=list)


class AgentState(BaseModel):
    """Mutable state carried through the entire pipeline."""
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    raw_query: str = ""
    enhanced_query: str = ""
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    all_retrieved_chunks: list[TextChunk] = Field(default_factory=list)
    extracted_entities: list[str] = Field(default_factory=list)
    draft_answer: str = ""
    final_answer: str = ""
    confidence: float = 0.0
    current_step: PipelineStep = PipelineStep.QUERY_ENHANCEMENT
    iteration: int = 0
    max_iterations: int = 3
    top_k: int = 10
    traces: list[ReasoningTrace] = Field(default_factory=list)
    verification_passed: bool = False
    is_complete: bool = False

    def log(self, step: PipelineStep, message: str, data: dict[str, Any] | None = None) -> None:
        self.traces.append(ReasoningTrace(step=step, message=message, data=data or {}))

    def advance_to(self, step: PipelineStep) -> None:
        self.current_step = step


# ──────────────────────────────────────────────
#  API Request / Response
# ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)


class SourceSnippet(BaseModel):
    document_name: str
    section: str
    page: int | None = None
    text_preview: str


class AgentStepLog(BaseModel):
    step: str
    message: str
    timestamp: float


class QueryResponse(BaseModel):
    session_id: str
    query: str
    enhanced_query: str
    answer: str
    confidence: float
    sources: list[SourceSnippet]
    reasoning_steps: list[AgentStepLog]
    # Business actionability fields
    priority: str = "normal"  # critical, high, normal, low
    escalation_needed: bool = False
    escalation_reason: str = ""
    action_summary: str = ""


# ──────────────────────────────────────────────
#  Feedback (HITL) Models
# ──────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    """User submits feedback on a previous answer."""
    query_id: str = Field(..., description="session_id from the QueryResponse")
    is_helpful: bool = Field(..., description="True = thumbs up, False = thumbs down")


class FeedbackResponse(BaseModel):
    """Confirmation returned after feedback is recorded."""
    query_id: str
    stored: bool
    message: str
