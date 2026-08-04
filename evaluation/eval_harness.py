"""Evaluation harness: runs all test cases, computes metrics, generates report.

Usage:
    python -m evaluation.eval_harness
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from agent.pipeline import AgenticPipeline
from models import AgentState
from preprocessing.indexer import IndexStore
from preprocessing.loader import load_all_documents
from preprocessing.chunker import chunk_all_documents
from evaluation.eval_models import (
    TestCase,
    RetrievalMetrics,
    CitationMetrics,
    AnswerMetrics,
    SingleEvalResult,
    EvalSummary,
)

# ──────────────────────────────────────────────
#  Official Test Cases (from problem statement)
# ──────────────────────────────────────────────

TEST_CASES: list[TestCase] = [
    TestCase(
        id=1,
        question="What property do I set if I want the printers to enable after a restart?",
        expected_keywords=["enable", "restart", "printer", "property"],
        expected_documents=[],
        category="configuration",
    ),
    TestCase(
        id=2,
        question="How much RAM does the primary server need if I will be doing document-level processing?",
        expected_keywords=["RAM", "memory", "primary server", "document-level", "processing", "GB"],
        expected_documents=[],
        category="hardware",
    ),
    TestCase(
        id=3,
        question="How much hard drive space should I allocate for DB2 logs?",
        expected_keywords=["hard drive", "disk", "space", "DB2", "logs", "GB"],
        expected_documents=[],
        category="configuration",
    ),
    TestCase(
        id=4,
        question="Does RPD work with FusionPro?",
        expected_keywords=["FusionPro", "ProcessDirector", "RPD", "integration", "support"],
        expected_documents=[],
        category="software",
    ),
    TestCase(
        id=5,
        question="What operating system does RPD run on?",
        expected_keywords=["operating system", "OS", "Windows", "Linux", "AIX", "ProcessDirector"],
        expected_documents=[],
        category="software",
    ),
    TestCase(
        id=6,
        question="How do I create a workflow?",
        expected_keywords=["workflow", "create", "step", "process"],
        expected_documents=[],
        category="configuration",
    ),
    TestCase(
        id=7,
        question="What programs does RPD integrate with?",
        expected_keywords=["integrate", "program", "software", "ProcessDirector", "compatibility"],
        expected_documents=[],
        category="software",
    ),
    TestCase(
        id=8,
        question="What is the command to shut down RPD?",
        expected_keywords=["command", "shut down", "stop", "ProcessDirector"],
        expected_documents=[],
        category="software",
    ),
    TestCase(
        id=9,
        question="How do I use locations?",
        expected_keywords=["location", "use", "configure", "setup"],
        expected_documents=[],
        category="configuration",
    ),
    TestCase(
        id=10,
        question="What inserters does RPD support?",
        expected_keywords=["inserter", "support", "ProcessDirector", "hardware"],
        expected_documents=[],
        category="hardware",
    ),
]


# ──────────────────────────────────────────────
#  Metric Computation
# ──────────────────────────────────────────────

def _compute_retrieval_metrics(state: AgentState, test_case: TestCase) -> RetrievalMetrics:
    """Compute retrieval quality metrics from agent state."""
    chunks = state.all_retrieved_chunks
    if not chunks:
        return RetrievalMetrics()

    # All text from retrieved chunks (lowered)
    all_text = " ".join(c.text.lower() for c in chunks)

    # Keyword hit rate
    hits = sum(1 for kw in test_case.expected_keywords if kw.lower() in all_text)
    keyword_hit = hits / len(test_case.expected_keywords) if test_case.expected_keywords else 0.0

    # Document hit rate
    retrieved_docs = set(c.metadata.document_name for c in chunks)
    if test_case.expected_documents:
        doc_hits = sum(1 for d in test_case.expected_documents if d in retrieved_docs)
        doc_hit = doc_hits / len(test_case.expected_documents)
    else:
        doc_hit = 1.0 if retrieved_docs else 0.0

    avg_score = sum(c.score for c in chunks) / len(chunks) if chunks else 0.0

    return RetrievalMetrics(
        total_chunks_retrieved=len(chunks),
        unique_documents_hit=len(retrieved_docs),
        keyword_hit_rate=round(keyword_hit, 3),
        document_hit_rate=round(doc_hit, 3),
        avg_chunk_score=round(avg_score, 4),
    )


def _compute_citation_metrics(answer: str) -> CitationMetrics:
    """Count and validate citations in the final answer."""
    # Pattern: [Source: X, Section: Y, Page: Z] or [Source: X, Section: Y]
    citation_pattern = re.compile(
        r"\[Source:\s*([^,\]]+?)(?:,\s*Section:\s*([^,\]]+?))?(?:,\s*Page:\s*(\d+))?\]",
        re.IGNORECASE,
    )
    matches = citation_pattern.findall(answer)

    total = len(matches)
    with_doc = sum(1 for m in matches if m[0].strip())
    with_section = sum(1 for m in matches if m[1].strip())
    with_page = sum(1 for m in matches if m[2].strip())

    completeness = 0.0
    if total > 0:
        # Full citation = has doc + section + page
        full = sum(1 for m in matches if m[0].strip() and m[1].strip() and m[2].strip())
        # Partial citation = has doc + section (no page is acceptable for HTML)
        partial = sum(1 for m in matches if m[0].strip() and m[1].strip())
        completeness = partial / total  # at minimum doc + section

    return CitationMetrics(
        total_citations=total,
        citations_with_document=with_doc,
        citations_with_section=with_section,
        citations_with_page=with_page,
        citation_completeness=round(completeness, 3),
    )


def _compute_answer_metrics(state: AgentState) -> AnswerMetrics:
    """Compute answer quality metrics."""
    is_fallback = "Insufficient Evidence" in state.final_answer

    return AnswerMetrics(
        answer_length=len(state.final_answer),
        confidence_score=round(state.confidence, 3),
        is_fallback=is_fallback,
        verification_passed=state.verification_passed,
        iterations_used=state.iteration,
        sub_questions_generated=len(state.sub_questions),
        sub_questions_answered=sum(1 for sq in state.sub_questions if sq.answered),
    )


def _compute_summary(results: list[SingleEvalResult]) -> EvalSummary:
    """Aggregate metrics across all results."""
    if not results:
        return EvalSummary()

    successful = [r for r in results if not r.error and not r.answer_quality.is_fallback]
    fallbacks = [r for r in results if r.answer_quality.is_fallback]
    errors = [r for r in results if r.error]

    n = len(results)
    return EvalSummary(
        total_cases=n,
        successful_cases=len(successful),
        fallback_cases=len(fallbacks),
        error_cases=len(errors),
        avg_confidence=round(sum(r.answer_quality.confidence_score for r in results) / n, 3),
        avg_retrieval_keyword_hit=round(sum(r.retrieval.keyword_hit_rate for r in results) / n, 3),
        avg_retrieval_doc_hit=round(sum(r.retrieval.document_hit_rate for r in results) / n, 3),
        avg_citation_completeness=round(sum(r.citations.citation_completeness for r in results) / n, 3),
        avg_iterations=round(sum(r.answer_quality.iterations_used for r in results) / n, 2),
        avg_time_seconds=round(sum(r.total_time_seconds for r in results) / n, 2),
        avg_chunks_retrieved=round(sum(r.retrieval.total_chunks_retrieved for r in results) / n, 1),
        verification_pass_rate=round(
            sum(1 for r in results if r.answer_quality.verification_passed) / n, 3
        ),
    )


# ──────────────────────────────────────────────
#  Report Generation
# ──────────────────────────────────────────────

def _generate_markdown_report(results: list[SingleEvalResult], summary: EvalSummary) -> str:
    """Generate a human-readable markdown evaluation report."""
    lines: list[str] = []
    lines.append("# Evaluation Report — Ricoh Agentic RAG System\n")
    lines.append(f"**Test Cases:** {summary.total_cases} | "
                 f"**Successful:** {summary.successful_cases} | "
                 f"**Fallback:** {summary.fallback_cases} | "
                 f"**Errors:** {summary.error_cases}\n")

    # Summary table
    lines.append("## Aggregate Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Avg Confidence | {summary.avg_confidence:.1%} |")
    lines.append(f"| Avg Keyword Hit Rate (Retrieval) | {summary.avg_retrieval_keyword_hit:.1%} |")
    lines.append(f"| Avg Citation Completeness | {summary.avg_citation_completeness:.1%} |")
    lines.append(f"| Verification Pass Rate | {summary.verification_pass_rate:.1%} |")
    lines.append(f"| Avg Iterations Used | {summary.avg_iterations:.1f} |")
    lines.append(f"| Avg Response Time | {summary.avg_time_seconds:.1f}s |")
    lines.append(f"| Avg Chunks Retrieved | {summary.avg_chunks_retrieved:.0f} |")
    lines.append("")

    # Per-question results
    lines.append("## Per-Question Results\n")
    for r in results:
        status = "✅" if r.answer_quality.verification_passed else ("⚠️ FALLBACK" if r.answer_quality.is_fallback else "❌ FAILED")
        lines.append(f"### Q{r.test_case.id}: {r.test_case.question}\n")
        lines.append(f"**Status:** {status} | "
                     f"**Confidence:** {r.answer_quality.confidence_score:.1%} | "
                     f"**Time:** {r.total_time_seconds:.1f}s | "
                     f"**Iterations:** {r.answer_quality.iterations_used}\n")

        lines.append(f"**Retrieval:** {r.retrieval.total_chunks_retrieved} chunks, "
                     f"keyword hit={r.retrieval.keyword_hit_rate:.0%}, "
                     f"{r.retrieval.unique_documents_hit} docs\n")

        lines.append(f"**Citations:** {r.citations.total_citations} total, "
                     f"completeness={r.citations.citation_completeness:.0%}\n")

        if r.enhanced_query and r.enhanced_query != r.test_case.question:
            lines.append(f"**Enhanced Query:** {r.enhanced_query}\n")

        lines.append(f"**Answer:**\n")
        # Truncate long answers for readability
        answer_preview = r.answer[:1500] + "..." if len(r.answer) > 1500 else r.answer
        lines.append(f"```\n{answer_preview}\n```\n")

        if r.error:
            lines.append(f"**Error:** {r.error}\n")

        lines.append("---\n")

    # Metric explanations
    lines.append("## Metric Definitions\n")
    lines.append("| Metric | What It Measures | Why It Matters |")
    lines.append("|--------|-----------------|----------------|")
    lines.append("| Confidence Score | LLM self-assessed confidence (0-1) from verification step | Indicates how well the evidence supports the answer |")
    lines.append("| Keyword Hit Rate | % of expected keywords found in retrieved chunks | Measures retrieval relevance — are we finding the right passages? |")
    lines.append("| Citation Completeness | % of citations that include document + section (+ page) | Traceability requirement — every claim must be sourceable |")
    lines.append("| Verification Pass Rate | % of answers that passed the self-verification check | Hallucination control — answers must be grounded in sources |")
    lines.append("| Iterations Used | How many retrieval loops the agent needed | Lower = question was straightforward; higher = agent had to work |")
    lines.append("| Response Time | End-to-end time from query to final answer | Must be practical for real-time use (<30s target) |")
    lines.append("")

    lines.append("## Limitations of This Evaluation\n")
    lines.append("1. **Keyword hit rate is a proxy.** A high rate means relevant chunks were retrieved, but doesn't guarantee the answer is correct. Manual review is needed for ground truth.\n")
    lines.append("2. **Confidence is self-reported.** The LLM rates its own confidence, which may not correlate with actual accuracy. Cross-validation with human judgments is the gold standard.\n")
    lines.append("3. **Citation completeness ≠ citation correctness.** We count well-formed citations but don't verify they point to the right passage. A dedicated citation verification tool would improve this.\n")
    lines.append("4. **No ground truth answers.** The test cases define expected keywords but not exact expected answers. Human evaluation of answer correctness is needed for a complete assessment.\n")

    return "\n".join(lines)


# ──────────────────────────────────────────────
#  Main Runner
# ──────────────────────────────────────────────

def _build_or_load_index() -> IndexStore:
    store = IndexStore(embedding_model_name=settings.embedding_model)
    if store.exists(settings.index_dir):
        print(f"[*] Loading index from {settings.index_dir}...")
        store.load(settings.index_dir)
        return store

    print(f"[*] Building index from {settings.data_dir}...")
    docs = load_all_documents(settings.data_dir)
    if not docs:
        print(f"[!] No documents found in {settings.data_dir}")
        sys.exit(1)
    chunks = chunk_all_documents(docs, settings.chunk_size, settings.chunk_overlap)
    store.build(chunks)
    store.save(settings.index_dir)
    return store


async def run_evaluation(
    test_cases: list[TestCase] | None = None,
    output_dir: Path | None = None,
) -> tuple[list[SingleEvalResult], EvalSummary]:
    """Run the full evaluation suite."""
    cases = test_cases or TEST_CASES
    output_dir = output_dir or Path("./evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    store = _build_or_load_index()
    pipeline = AgenticPipeline(store)

    results: list[SingleEvalResult] = []

    print(f"\n{'='*60}")
    print(f"  EVALUATION: Running {len(cases)} test cases")
    print(f"  Provider: {settings.llm_provider} | Model: {settings.active_model_name}")
    print(f"{'='*60}\n")

    for tc in cases:
        print(f"[Q{tc.id}] {tc.question}")
        start = time.time()

        try:
            state = await pipeline.run(tc.question)
            elapsed = time.time() - start

            result = SingleEvalResult(
                test_case=tc,
                answer=state.final_answer,
                enhanced_query=state.enhanced_query,
                retrieval=_compute_retrieval_metrics(state, tc),
                citations=_compute_citation_metrics(state.final_answer),
                answer_quality=_compute_answer_metrics(state),
                reasoning_step_count=len(state.traces),
                total_time_seconds=round(elapsed, 2),
            )
        except Exception as e:
            elapsed = time.time() - start
            logger.error(f"Error on Q{tc.id}: {e}")
            result = SingleEvalResult(
                test_case=tc,
                total_time_seconds=round(elapsed, 2),
                error=str(e),
            )

        results.append(result)
        status = "✅" if result.answer_quality.verification_passed else "❌"
        print(f"  {status} conf={result.answer_quality.confidence_score:.0%} "
              f"cite={result.citations.total_citations} "
              f"time={result.total_time_seconds:.1f}s "
              f"iter={result.answer_quality.iterations_used}")

    # Compute summary
    summary = _compute_summary(results)

    # Save results
    results_json = {
        "summary": summary.model_dump(),
        "results": [r.model_dump() for r in results],
    }
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(results_json, f, indent=2, default=str)

    report_md = _generate_markdown_report(results, summary)
    with open(output_dir / "eval_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # Print summary
    print(f"\n{'='*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Cases:        {summary.total_cases}")
    print(f"  Successful:   {summary.successful_cases}")
    print(f"  Fallback:     {summary.fallback_cases}")
    print(f"  Errors:       {summary.error_cases}")
    print(f"  Avg Conf:     {summary.avg_confidence:.1%}")
    print(f"  Keyword Hit:  {summary.avg_retrieval_keyword_hit:.1%}")
    print(f"  Citation:     {summary.avg_citation_completeness:.1%}")
    print(f"  Verify Rate:  {summary.verification_pass_rate:.1%}")
    print(f"  Avg Time:     {summary.avg_time_seconds:.1f}s")
    print(f"{'='*60}")
    print(f"\n  Report saved to: {output_dir / 'eval_report.md'}")
    print(f"  JSON saved to:   {output_dir / 'eval_results.json'}")

    return results, summary


async def main():
    await run_evaluation()


if __name__ == "__main__":
    asyncio.run(main())
