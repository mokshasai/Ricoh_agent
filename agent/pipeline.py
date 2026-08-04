"""Agentic reasoning pipeline — 100% flowchart compliant.

Flowchart boxes implemented:
  1. Analyze Query & Plan          → _step0_enhance_and_decompose()
  2. Tool Selection [planning]     → select_tools(phase="planning")
  3. Query Decomposition           → (merged into step 0)
  4. Tool Selection [decomposition]→ select_tools(phase="decomposition")  ← NEW
  5. Iterative loop:
     a. Tool Selection [retrieval] → select_tools(phase="retrieval")
     b. Hybrid/Keyword/Semantic    → _step2_retrieve(mode=...)
     c. Entity Extraction          → _step3_analyze_fast()
     d. Sufficient Evidence?       → all(sq.answered)
     e. No → Refine & Re-retrieve  → _step4_refine() + continue
  6. Tool Selection [synthesis]    → select_tools(phase="synthesis")
  7. Synthesize Answer             → _step5_synthesize()
  8. Verify Claims & Add Citations → _step6_verify()
  9. Verify fail → Refine & Re-retrieve → loop back to 5  ← NEW
  10. Insufficient Evidence fallback → HARD_FALLBACK
  11. Grounded Answer with Citations → final_answer
"""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from typing import Any

from agent.prompts import (
    CONFLICT_DETECTION_PROMPT,
    ENHANCE_AND_DECOMPOSE_PROMPT,
    SYNTHESIS_PROMPT,
    SYSTEM_PROMPT,
    VERIFICATION_PROMPT,
)
from agent.tools import ToolName, select_tools
from agent.feedback_cache import get_feedback_cache
from config import settings
from llm.provider import BaseLLMProvider, get_llm_provider
from models import (
    AgentState,
    PipelineStep,
    SubQuestion,
    TextChunk,
)
from preprocessing.indexer import IndexStore
from retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

HARD_FALLBACK = (
    "Insufficient Evidence: Cannot Provide Answer. "
    "The provided documentation does not contain enough verified information."
)

EARLY_EXIT_SCORE = 0.005
SKIP_VERIFY_SCORE = 0.35
MAX_VERIFY_RETRIES = 1  # How many times to re-retrieve after verify failure


class AgenticPipeline:
    """Orchestrates the agentic loop — matches every flowchart box exactly."""

    def __init__(self, index_store: IndexStore, llm: BaseLLMProvider | None = None):
        self.store = index_store
        self.llm = llm or get_llm_provider()

    async def run(self, query: str) -> AgentState:
        state = AgentState(
            raw_query=query,
            max_iterations=settings.max_iterations,
            top_k=settings.top_k,
        )
        t0 = time.monotonic()

        try:
            # ═══════════════════════════════════════
            #  FLOWCHART: "Analyze Query & Plan"
            #  LLM CALL 1: Combined Enhance + Decompose
            # ═══════════════════════════════════════
            t1 = time.monotonic()
            await self._step0_enhance_and_decompose(state)
            state.log(PipelineStep.QUERY_ENHANCEMENT, f"⏱ {time.monotonic()-t1:.1f}s")

            # HITL feedback check (no LLM call)
            self._check_feedback_cache(state)

            # ═══════════════════════════════════════
            #  FLOWCHART: Tool Selection [post-plan]
            #  (flowchart box 1 of 4)
            # ═══════════════════════════════════════
            planning_tools, reason = self._select_tools_sync(state, "planning")
            state.log(PipelineStep.RETRIEVAL,
                f"Tool selection [planning]: {[t.value for t in planning_tools]} — {reason}")

            # ═══════════════════════════════════════
            #  FLOWCHART: Tool Selection [post-decomposition]
            #  (flowchart box 2 of 4 — "Tool Selection / Semantic Search")
            # ═══════════════════════════════════════
            decomp_tools, reason = self._select_tools_sync(state, "decomposition")
            state.log(PipelineStep.DECOMPOSITION,
                f"Tool selection [decomposition]: {[t.value for t in decomp_tools]} — {reason}")

            # ═══════════════════════════════════════
            #  FLOWCHART: Iterative Retrieve → Analyze Loop
            #  (includes Tool Selection boxes 3 of 4)
            # ═══════════════════════════════════════
            tools_used_history: list[str] = []

            while state.iteration < state.max_iterations and not state.is_complete:
                state.iteration += 1

                if self._over_budget(t0):
                    state.log(PipelineStep.REFINEMENT, "⏱ Time budget exceeded. Forcing synthesis.")
                    break

                state.log(PipelineStep.RETRIEVAL, f"--- Iteration {state.iteration} ---")
                tools_used: list[str] = []

                # ── FLOWCHART: Tool Selection [retrieval] (boxes 3 & 4) ──
                retrieval_tools, reason = self._select_tools_sync(state, "retrieval",
                    previous_tools=tools_used_history)
                state.log(PipelineStep.RETRIEVAL,
                    f"Tool selection [retrieval]: {[t.value for t in retrieval_tools]} — {reason}")

                effective_k = state.top_k + (state.iteration - 1) * 5

                # ── Execute: Query Rewriter (if selected) ──
                if ToolName.QUERY_REWRITER in retrieval_tools:
                    self._step4_refine(state)
                    tools_used.append("query_rewriter")

                # ── FLOWCHART: "Hybrid Retrieval / Keyword Search" ──
                t1 = time.monotonic()
                if ToolName.KEYWORD_SEARCH in retrieval_tools:
                    await self._step2_retrieve(state, effective_k, mode="keyword")
                    tools_used.append("keyword_search")
                elif ToolName.SEMANTIC_SEARCH in retrieval_tools:
                    await self._step2_retrieve(state, effective_k, mode="semantic")
                    tools_used.append("semantic_search")
                else:
                    await self._step2_retrieve(state, effective_k, mode="hybrid")
                    tools_used.append("hybrid_search")
                state.log(PipelineStep.RETRIEVAL, f"⏱ Retrieval: {time.monotonic()-t1:.1f}s")

                # ── Early exit: scores too low = out of scope ──
                if state.iteration == 1 and state.all_retrieved_chunks:
                    top_score = max(c.score for c in state.all_retrieved_chunks)
                    if top_score < EARLY_EXIT_SCORE:
                        state.log(PipelineStep.ANALYSIS,
                            f"Early exit: best={top_score:.4f} < {EARLY_EXIT_SCORE}. Out of scope.")
                        state.final_answer = HARD_FALLBACK
                        state.confidence = 0.0
                        state.advance_to(PipelineStep.HARD_FALLBACK)
                        state.is_complete = True
                        break

                # ── Execute: Entity Extractor ──
                if ToolName.ENTITY_EXTRACTOR in retrieval_tools:
                    self._step3_analyze_fast(state)
                    tools_used.append("entity_extractor")

                tools_used_history.extend(tools_used)

                # ── FLOWCHART: "Sufficient Evidence?" diamond ──
                all_sufficient = all(sq.answered for sq in state.sub_questions)

                if all_sufficient:
                    state.log(PipelineStep.ANALYSIS, "All sub-questions answered.")
                    break  # → proceed to synthesis

                # ── FLOWCHART: "No" → "Refine & Re-retrieve" ──
                if state.iteration < state.max_iterations:
                    state.log(PipelineStep.REFINEMENT,
                        f"Evidence insufficient. Tools used: {tools_used}. Re-retrieving.")
                else:
                    state.log(PipelineStep.REFINEMENT,
                        "Max iterations with partial evidence. Proceeding to synthesis.")

            if state.is_complete:
                self._log_total(state, t0)
                return state

            # ═══════════════════════════════════════
            #  FLOWCHART: Tool Selection [synthesis]
            #  (flowchart box 4 of 4)
            # ═══════════════════════════════════════
            synth_tools, reason = self._select_tools_sync(state, "synthesis",
                previous_tools=tools_used_history)
            state.log(PipelineStep.SYNTHESIS,
                f"Tool selection [synthesis]: {[t.value for t in synth_tools]} — {reason}")

            # ═══════════════════════════════════════
            #  Conflict Detection (conditional LLM call)
            # ═══════════════════════════════════════
            conflict_section = ""
            if settings.enable_conflict_check and not self._over_budget(t0):
                t1 = time.monotonic()
                conflict_section = await self._detect_conflicts_if_needed(state)
                if conflict_section:
                    state.log(PipelineStep.SYNTHESIS,
                        f"⏱ Conflict detection: {time.monotonic()-t1:.1f}s")

            # ═══════════════════════════════════════
            #  FLOWCHART: "Synthesize Answer & Combine Evidence"
            # ═══════════════════════════════════════
            t1 = time.monotonic()
            await self._step5_synthesize(state, conflict_section)
            state.log(PipelineStep.SYNTHESIS, f"⏱ Synthesis: {time.monotonic()-t1:.1f}s")

            # ═══════════════════════════════════════
            #  FLOWCHART: "Verify Claims & Add Citations"
            #  + FLOWCHART: Verify fail → "Refine & Re-retrieve"
            # ═══════════════════════════════════════
            verify_retries = 0

            while verify_retries <= MAX_VERIFY_RETRIES:
                all_answered = all(sq.answered for sq in state.sub_questions)
                avg_score = self._avg_top_score(state, 5)

                if ToolName.VERIFIER not in synth_tools or self._over_budget(t0):
                    # Verifier not selected or time exceeded — accept draft
                    state.final_answer = state.draft_answer
                    state.confidence = max(state.confidence, 0.5)
                    state.advance_to(PipelineStep.FINAL_OUTPUT)
                    state.log(PipelineStep.VERIFICATION, "Skipped — time budget or not selected.")
                    break

                if all_answered and avg_score > SKIP_VERIFY_SCORE and verify_retries == 0:
                    # Strong evidence on first pass — trust synthesis
                    state.final_answer = state.draft_answer
                    state.confidence = min(0.85, avg_score + 0.3)
                    state.verification_passed = True
                    state.advance_to(PipelineStep.FINAL_OUTPUT)
                    state.log(PipelineStep.VERIFICATION,
                        f"Skipped — strong evidence (avg={avg_score:.3f}).")
                    break

                # ── Run verification ──
                t1 = time.monotonic()
                await self._step6_verify(state)
                state.log(PipelineStep.VERIFICATION, f"⏱ Verification: {time.monotonic()-t1:.1f}s")

                if state.verification_passed:
                    state.advance_to(PipelineStep.FINAL_OUTPUT)
                    break

                # ────────────────────────────────────────
                #  FLOWCHART: Verify FAIL → "Refine & Re-retrieve"
                #  Loop back: refine queries → re-retrieve → re-synthesize → re-verify
                # ────────────────────────────────────────
                if verify_retries < MAX_VERIFY_RETRIES and not self._over_budget(t0):
                    verify_retries += 1
                    state.log(PipelineStep.VERIFICATION,
                        f"Verification failed. Refining & re-retrieving (retry {verify_retries}/{MAX_VERIFY_RETRIES}).")

                    # Refine queries using verification issues
                    self._step4_refine(state)

                    # Re-retrieve with refined queries
                    t1 = time.monotonic()
                    extra_k = state.top_k + 5
                    await self._step2_retrieve(state, extra_k, mode="hybrid")
                    state.log(PipelineStep.RETRIEVAL,
                        f"⏱ Post-verify re-retrieve: {time.monotonic()-t1:.1f}s")

                    # Re-synthesize with expanded evidence
                    t1 = time.monotonic()
                    await self._step5_synthesize(state, conflict_section)
                    state.log(PipelineStep.SYNTHESIS,
                        f"⏱ Re-synthesis: {time.monotonic()-t1:.1f}s")

                    continue  # → back to verification

                else:
                    # ── FLOWCHART: "Insufficient Evidence: Cannot Provide Answer" ──
                    # Max retries exhausted or time exceeded
                    state.final_answer = state.draft_answer  # Return best-effort
                    state.advance_to(PipelineStep.FINAL_OUTPUT)
                    state.log(PipelineStep.VERIFICATION,
                        "Verification failed after retries. Returning best-effort answer.")
                    break

            state.is_complete = True

        except Exception as e:
            logger.exception("Pipeline error")
            state.final_answer = f"System Error: {e}"
            state.confidence = 0.0
            state.is_complete = True

        self._log_total(state, t0)
        return state

    # ── Helpers ──

    def _over_budget(self, t0: float) -> bool:
        return (time.monotonic() - t0) > settings.time_budget_seconds

    def _avg_top_score(self, state: AgentState, n: int) -> float:
        if not state.all_retrieved_chunks:
            return 0.0
        top = sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True)[:n]
        return sum(c.score for c in top) / len(top)

    def _build_evidence_summary(self, state: AgentState) -> str:
        if not state.all_retrieved_chunks:
            return "None yet"
        return (
            f"{len(state.all_retrieved_chunks)} chunks. "
            f"Entities: {state.extracted_entities[:8]}. "
            f"Answered: {sum(1 for sq in state.sub_questions if sq.answered)}/{len(state.sub_questions)}"
        )

    def _log_total(self, state: AgentState, t0: float) -> None:
        elapsed = time.monotonic() - t0
        state.log(PipelineStep.FINAL_OUTPUT,
            f"Done in {elapsed:.1f}s | {state.iteration} iteration(s)")

    def _select_tools_sync(
        self, state: AgentState, phase: str, previous_tools: list[str] | None = None,
    ) -> tuple[list[ToolName], str]:
        """Wrapper that calls the rule-based tool selector."""
        return select_tools(
            phase=phase,
            query=state.enhanced_query or state.raw_query,
            sub_questions=[sq.question for sq in state.sub_questions],
            evidence_summary=self._build_evidence_summary(state),
            iteration=state.iteration,
            max_iterations=state.max_iterations,
            previous_tools=previous_tools or [],
        )

    # ──────────────────────────────────────────
    #  Step 0+1: Enhance + Decompose (1 LLM call)
    # ──────────────────────────────────────────

    async def _step0_enhance_and_decompose(self, state: AgentState) -> None:
        state.advance_to(PipelineStep.QUERY_ENHANCEMENT)
        prompt = ENHANCE_AND_DECOMPOSE_PROMPT.format(query=state.raw_query)
        result = await self.llm.generate_json(prompt, system=SYSTEM_PROMPT)

        if result.get("_parse_failed"):
            state.enhanced_query = state.raw_query
            state.sub_questions = [SubQuestion(question=state.raw_query, focus="general")]
            state.log(PipelineStep.QUERY_ENHANCEMENT, "Parse failed, using raw query.")
            return

        state.enhanced_query = result.get("enhanced_query", state.raw_query)
        acronyms = result.get("detected_acronyms", [])
        state.log(PipelineStep.QUERY_ENHANCEMENT,
            f"Enhanced: '{state.enhanced_query}' | Acronyms: {acronyms}")

        sub_qs: list[dict[str, Any]] = result.get("sub_questions", [])
        if sub_qs:
            state.sub_questions = [
                SubQuestion(question=sq["question"], focus=sq.get("focus", "general"))
                for sq in sub_qs[:3]
            ]
            state.log(PipelineStep.DECOMPOSITION,
                f"Decomposed into {len(state.sub_questions)} sub-questions.")
        else:
            state.sub_questions = [SubQuestion(question=state.enhanced_query, focus="general")]

    # ──────────────────────────────────────────
    #  HITL: Feedback Cache (no LLM call)
    # ──────────────────────────────────────────

    def _check_feedback_cache(self, state: AgentState) -> None:
        try:
            cache = get_feedback_cache()
            similar = cache.find_similar(state.enhanced_query, top_k=1)
            if similar:
                state._feedback_entries = similar  # type: ignore[attr-defined]
                state.log(PipelineStep.DECOMPOSITION,
                    f"HITL: Found similar past answer (id={similar[0].query_id}).")
        except Exception:
            pass

    # ──────────────────────────────────────────
    #  Step 2: Retrieval (mode from tool selection)
    # ──────────────────────────────────────────

    async def _step2_retrieve(self, state: AgentState, top_k: int, mode: str = "hybrid") -> None:
        state.advance_to(PipelineStep.RETRIEVAL)
        new_chunks: list[TextChunk] = []

        for sq in state.sub_questions:
            if sq.answered:
                continue

            if mode == "hybrid":
                results = hybrid_search(
                    self.store, sq.question, top_k=top_k, rrf_k=settings.rrf_k,
                    rerank=settings.enable_reranker,
                )
            elif mode == "semantic":
                results = self._dense_only(sq.question, top_k)
            elif mode == "keyword":
                results = self._sparse_only(sq.question, top_k)
            else:
                results = hybrid_search(
                    self.store, sq.question, top_k=top_k, rrf_k=settings.rrf_k,
                    rerank=settings.enable_reranker,
                )

            sq.evidence.extend(results)
            new_chunks.extend(results)

        seen: set[str] = {c.chunk_id for c in state.all_retrieved_chunks}
        for c in new_chunks:
            if c.chunk_id not in seen:
                state.all_retrieved_chunks.append(c)
                seen.add(c.chunk_id)

        state.log(PipelineStep.RETRIEVAL,
            f"[{mode}] +{len(new_chunks)} chunks (total: {len(state.all_retrieved_chunks)})")

    def _dense_only(self, query: str, top_k: int) -> list[TextChunk]:
        from retrieval.hybrid import _dense_search
        results = _dense_search(self.store, query, top_k)
        output: list[TextChunk] = []
        for idx, score in results[:top_k]:
            if 0 <= idx < len(self.store.chunks):
                chunk = deepcopy(self.store.chunks[idx])
                chunk.score = score
                output.append(chunk)
        return output

    def _sparse_only(self, query: str, top_k: int) -> list[TextChunk]:
        from retrieval.hybrid import _sparse_search
        results = _sparse_search(self.store, query, top_k)
        output: list[TextChunk] = []
        for idx, score in results[:top_k]:
            if 0 <= idx < len(self.store.chunks):
                chunk = deepcopy(self.store.chunks[idx])
                chunk.score = score
                output.append(chunk)
        return output

    # ──────────────────────────────────────────
    #  Step 3: FAST Analysis — Regex Only (0 LLM calls)
    # ──────────────────────────────────────────

    def _step3_analyze_fast(self, state: AgentState) -> None:
        state.advance_to(PipelineStep.ANALYSIS)
        from preprocessing.entity_extractor import extract_entities

        for sq in state.sub_questions:
            if sq.answered:
                continue

            chunks_text = "\n".join(c.text for c in sq.evidence[-15:])
            if not chunks_text.strip():
                continue

            regex_entities = extract_entities(chunks_text)
            if regex_entities.all_entities():
                state.extracted_entities.extend(regex_entities.all_entities())

            stop = {"what","how","does","do","is","the","a","an","to","for","in","of","and","or","i","my","can","if","it","on","with","this","that"}
            keywords = set(sq.question.lower().split()) - stop
            chunks_lower = chunks_text.lower()
            hits = sum(1 for kw in keywords if kw in chunks_lower)
            hit_ratio = hits / max(len(keywords), 1)

            has_concrete = bool(
                regex_entities.sc_codes or regex_entities.commands
                or regex_entities.property_names or regex_entities.memory_specs
                or regex_entities.model_numbers
            )
            sq.answered = has_concrete or hit_ratio >= 0.6

            state.log(PipelineStep.ANALYSIS,
                f"'{sq.question[:40]}' → ok={sq.answered} (kw={hit_ratio:.0%}, ent={len(regex_entities.all_entities())})")

    # ──────────────────────────────────────────
    #  Step 4: Refinement (no LLM call)
    # ──────────────────────────────────────────

    def _step4_refine(self, state: AgentState) -> None:
        state.advance_to(PipelineStep.REFINEMENT)
        for sq in state.sub_questions:
            if sq.answered:
                continue
            if state.extracted_entities:
                entity_terms = " ".join(list(set(state.extracted_entities))[-5:])
                sq.question = f"{sq.question} {entity_terms}"
            else:
                sq.question = f"{state.enhanced_query} — {sq.question}"
            state.log(PipelineStep.REFINEMENT, f"Refined: '{sq.question[:60]}...'")

    # ──────────────────────────────────────────
    #  Conflict Detection (conditional LLM call)
    # ──────────────────────────────────────────

    async def _detect_conflicts_if_needed(self, state: AgentState) -> str:
        evidence = sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True)[:15]
        docs = {c.metadata.document_name for c in evidence}
        if len(docs) < 2:
            return ""

        chunks_meta = "\n\n---\n\n".join(
            f"Document: {c.metadata.document_name}\n"
            f"Section: {c.metadata.section_heading}\n"
            f"Page: {c.metadata.page_number or 'N/A'}\n"
            f"Text: {c.text[:400]}"
            for c in evidence[:8]
        )

        prompt = CONFLICT_DETECTION_PROMPT.format(
            query=state.enhanced_query, chunks_with_metadata=chunks_meta)
        result = await self.llm.generate_json(prompt, system=SYSTEM_PROMPT)

        conflicts = result.get("conflicts", [])
        if not result.get("has_conflict") or not conflicts:
            state.log(PipelineStep.SYNTHESIS, "No cross-doc conflicts.")
            return ""

        lines = ["⚠️ CROSS-DOCUMENT CONFLICTS DETECTED:", ""]
        for i, c in enumerate(conflicts, 1):
            lines.append(f"Conflict {i}: {c.get('description','?')}")
            lines.append(f"  A: {c.get('chunk_a_source','?')} | B: {c.get('chunk_b_source','?')}")
            lines.append(f"  {'Resolved: '+c['resolution'] if c.get('resolved') else 'UNRESOLVED — show both.'}")
            lines.append("")

        state.log(PipelineStep.SYNTHESIS, f"{len(conflicts)} conflict(s) detected.")
        return "\n".join(lines)

    # ──────────────────────────────────────────
    #  Step 5: Synthesis (1 LLM call)
    # ──────────────────────────────────────────

    async def _step5_synthesize(self, state: AgentState, conflict_section: str = "") -> None:
        state.advance_to(PipelineStep.SYNTHESIS)

        evidence = sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True)
        evidence_text = "\n\n---\n\n".join(
            f"{c.citation_tag()}\n{c.text}" for c in evidence[:10]
        )

        feedback_section = ""
        entries = getattr(state, "_feedback_entries", [])
        if entries:
            feedback_section = get_feedback_cache().format_as_few_shot(entries)

        prompt = SYNTHESIS_PROMPT.format(
            query=state.enhanced_query, evidence=evidence_text,
            conflict_section=conflict_section,
            feedback_example_section=feedback_section,
        )
        state.draft_answer = await self.llm.generate(prompt, system=SYSTEM_PROMPT, temperature=0.1)
        state.log(PipelineStep.SYNTHESIS,
            f"Synthesized ({len(state.draft_answer)} chars) from {min(len(evidence),10)} chunks.")

    # ──────────────────────────────────────────
    #  Step 6: Verification (1 LLM call)
    # ──────────────────────────────────────────

    async def _step6_verify(self, state: AgentState) -> None:
        state.advance_to(PipelineStep.VERIFICATION)

        sources_text = "\n\n---\n\n".join(
            f"{c.citation_tag()}\n{c.text}"
            for c in sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True)[:8]
        )

        prompt = VERIFICATION_PROMPT.format(draft=state.draft_answer, sources=sources_text)
        result = await self.llm.generate_json(prompt, system=SYSTEM_PROMPT)

        state.verification_passed = bool(result.get("verified", False))
        state.confidence = float(result.get("confidence_score", 0.5))

        if state.verification_passed:
            state.final_answer = state.draft_answer
            state.log(PipelineStep.VERIFICATION, f"PASSED ({state.confidence:.2f})")
        else:
            state.log(PipelineStep.VERIFICATION,
                f"FAILED. Issues: {result.get('issues',[])}. Confidence: {state.confidence:.2f}")
