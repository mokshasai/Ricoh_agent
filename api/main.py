"""FastAPI backend for the Ricoh Agentic RAG system."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent.pipeline import AgenticPipeline
from agent.feedback_cache import get_feedback_cache
from config import settings
from models import (
    AgentStepLog,
    AgentState,
    FeedbackRequest,
    FeedbackResponse,
    QueryRequest,
    QueryResponse,
    SourceSnippet,
)
from preprocessing.chunker import chunk_all_documents
from preprocessing.indexer import IndexStore
from preprocessing.loader import load_all_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Global state ──
_index_store: IndexStore | None = None
_pipeline: AgenticPipeline | None = None
# Cache recent responses so feedback endpoint can look up original query/answer
_recent_responses: dict[str, QueryResponse] = {}


def _build_or_load_index() -> IndexStore:
    store = IndexStore(embedding_model_name=settings.embedding_model)
    index_dir = settings.index_dir

    if store.exists(index_dir):
        logger.info("Loading existing index from disk...")
        store.load(index_dir)
        return store

    logger.info("No existing index found. Building from scratch...")
    data_dir = settings.data_dir
    if not data_dir.exists():
        raise RuntimeError(
            f"Data directory '{data_dir}' does not exist. "
            "Place your Ricoh documents in this directory."
        )

    docs = load_all_documents(data_dir)
    if not docs:
        raise RuntimeError(f"No supported documents found in {data_dir}")

    chunks = chunk_all_documents(docs, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise RuntimeError("Chunking produced zero chunks.")

    store.build(chunks)
    store.save(index_dir)
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _index_store, _pipeline
    _index_store = _build_or_load_index()
    _pipeline = AgenticPipeline(_index_store)
    logger.info("Pipeline ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Ricoh Agentic RAG System",
    description="Multi-step reasoning AI assistant for Ricoh technical support.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _state_to_response(state: AgentState) -> QueryResponse:
    """Convert internal AgentState to the API response schema."""
    # Deduplicate sources
    seen: set[str] = set()
    sources: list[SourceSnippet] = []
    for chunk in sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True):
        key = f"{chunk.metadata.document_name}:{chunk.metadata.section_heading}:{chunk.metadata.page_number}"
        if key in seen:
            continue
        seen.add(key)
        sources.append(SourceSnippet(
            document_name=chunk.metadata.document_name,
            section=chunk.metadata.section_heading,
            page=chunk.metadata.page_number,
            text_preview=chunk.text[:300],
        ))
        if len(sources) >= 15:
            break

    steps = [
        AgentStepLog(step=t.step.value, message=t.message, timestamp=t.timestamp)
        for t in state.traces
    ]

    # Business actionability: priority + escalation
    priority, escalation_needed, escalation_reason = _assess_priority(state)
    action_summary = _generate_action_summary(state)

    return QueryResponse(
        session_id=state.session_id,
        query=state.raw_query,
        enhanced_query=state.enhanced_query,
        answer=state.final_answer,
        confidence=state.confidence,
        sources=sources,
        reasoning_steps=steps,
        priority=priority,
        escalation_needed=escalation_needed,
        escalation_reason=escalation_reason,
        action_summary=action_summary,
    )


def _assess_priority(state: AgentState) -> tuple[str, bool, str]:
    """Determine priority level and whether human escalation is needed."""
    query_lower = state.raw_query.lower()
    answer_lower = state.final_answer.lower()

    # Critical: error codes, system down, data loss
    critical_signals = ["sc-", "error", "failure", "not responding", "data loss", "crash", "down"]
    is_critical = any(s in query_lower for s in critical_signals)

    # Escalation triggers
    escalation_needed = False
    escalation_reason = ""

    if "Insufficient Evidence" in state.final_answer:
        escalation_needed = True
        escalation_reason = "System could not find verified answer — human expert review required."
    elif state.confidence < 0.4:
        escalation_needed = True
        escalation_reason = f"Low confidence ({state.confidence:.0%}) — answer may be incomplete. Recommend expert verification."
    elif not state.verification_passed and state.iteration >= state.max_iterations:
        escalation_needed = True
        escalation_reason = "Answer could not be fully verified against source documentation."

    if is_critical:
        priority = "critical"
    elif escalation_needed:
        priority = "high"
    elif state.confidence >= 0.7:
        priority = "normal"
    else:
        priority = "high"

    return priority, escalation_needed, escalation_reason


def _generate_action_summary(state: AgentState) -> str:
    """Generate a one-line action summary for the technician."""
    if "Insufficient Evidence" in state.final_answer:
        return "ESCALATE: Consult senior technician or Ricoh support. Documentation does not cover this scenario."
    if state.confidence >= 0.7:
        return f"RESOLVED: Follow the {len(state.sub_questions)} step(s) above. Verified against {len(state.all_retrieved_chunks)} documentation chunks."
    return f"REVIEW: Answer provided with {state.confidence:.0%} confidence. Verify critical steps before proceeding."


# ── Endpoints ──

@app.post("/api/query", response_model=QueryResponse)
async def handle_query(req: QueryRequest):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    state = await _pipeline.run(req.query)
    response = _state_to_response(state)

    # Cache response for feedback lookups (keep last 200 to bound memory)
    _recent_responses[response.session_id] = response
    if len(_recent_responses) > 200:
        oldest_key = next(iter(_recent_responses))
        del _recent_responses[oldest_key]

    return response


@app.post("/api/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest):
    """HITL feedback endpoint.

    If is_helpful=True, caches the (query, answer) pair so future similar
    queries can use it as a dynamic few-shot example.
    """
    cached = _recent_responses.get(req.query_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail=f"No recent response found for query_id={req.query_id}. "
            "Feedback must be submitted during the same server session.",
        )

    cache = get_feedback_cache()
    stored = cache.add_feedback(
        query_id=req.query_id,
        query=cached.query,
        answer=cached.answer,
        is_helpful=req.is_helpful,
    )

    if req.is_helpful and stored:
        msg = "Positive feedback recorded. This answer will be used to improve future responses."
    elif req.is_helpful and not stored:
        msg = "Feedback already recorded for this query."
    else:
        msg = "Negative feedback noted. Thank you for helping us improve."

    logger.info(
        "Feedback: query_id=%s, helpful=%s, stored=%s",
        req.query_id, req.is_helpful, stored,
    )
    return FeedbackResponse(query_id=req.query_id, stored=stored, message=msg)


@app.get("/api/health")
async def health():
    chunks = len(_index_store.chunks) if _index_store else 0
    return {
        "status": "ok",
        "index_loaded": _index_store is not None,
        "total_chunks": chunks,
        "llm_provider": settings.llm_provider,
        "model": settings.active_model_name,
    }


# ── Serve frontend ──

_frontend_dir = Path(__file__).parent.parent / "frontend"
if _frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_frontend_dir)), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(str(_frontend_dir / "index.html"))
