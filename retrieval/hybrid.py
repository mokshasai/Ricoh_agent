"""Hybrid retrieval engine: FAISS (dense) + BM25 (sparse) + Cross-Encoder Re-ranking.

Two-stage pipeline:
  Stage 1: FAISS + BM25 → RRF fusion → top 25 candidates
  Stage 2: BGE cross-encoder re-ranks → top 5 final chunks
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from models import TextChunk
from preprocessing.indexer import IndexStore

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
#  Cross-Encoder Singleton (lazy-loaded)
# ──────────────────────────────────────────────

_reranker: object | None = None
_reranker_available: bool | None = None


def _get_reranker() -> object | None:
    """Lazy-load the BGE cross-encoder. Returns None if deps missing."""
    global _reranker, _reranker_available

    if _reranker_available is False:
        return None
    if _reranker is not None:
        return _reranker

    try:
        from FlagEmbedding import FlagReranker  # type: ignore[import-untyped]

        logger.info("Loading BGE cross-encoder: BAAI/bge-reranker-v2-m3 ...")
        _reranker = FlagReranker(
            "BAAI/bge-reranker-v2-m3",
            use_fp16=True,
        )
        _reranker_available = True
        logger.info("BGE cross-encoder loaded successfully.")
        return _reranker
    except ImportError:
        logger.warning(
            "FlagEmbedding not installed. Cross-encoder re-ranking disabled. "
            "Install with: pip install FlagEmbedding"
        )
        _reranker_available = False
        return None
    except Exception as e:
        logger.warning(f"Failed to load BGE cross-encoder: {e}. Re-ranking disabled.")
        _reranker_available = False
        return None


def rerank_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
) -> list[TextChunk]:
    """Stage 2: Cross-encoder re-ranking.

    Takes candidate chunks from Stage 1 (RRF), scores each (query, chunk.text)
    pair with the BGE cross-encoder, returns only the top_k best.

    Falls back to returning the input truncated to top_k if the reranker
    is unavailable — the system degrades gracefully, never crashes.
    """
    if not chunks:
        return []

    reranker = _get_reranker()

    if reranker is None:
        logger.debug("Reranker unavailable — returning RRF-ranked top-%d as-is.", top_k)
        return chunks[:top_k]

    # Build (query, passage) pairs for cross-encoder scoring
    pairs: list[list[str]] = [[query, chunk.text] for chunk in chunks]

    try:
        # FlagReranker.compute_score returns list[float] for multiple pairs
        scores: list[float] = reranker.compute_score(pairs, normalize=True)

        # Handle single-pair edge case (returns a bare float)
        if isinstance(scores, (float, int)):
            scores = [float(scores)]

        # Attach cross-encoder scores and sort
        scored: list[tuple[float, TextChunk]] = []
        for ce_score, chunk in zip(scores, chunks):
            reranked = deepcopy(chunk)
            reranked.score = float(ce_score)  # overwrite RRF score with CE score
            scored.append((float(ce_score), reranked))

        scored.sort(key=lambda x: x[0], reverse=True)

        result = [chunk for _, chunk in scored[:top_k]]

        logger.info(
            "Re-ranked %d → %d chunks. Score range: [%.4f, %.4f]",
            len(chunks),
            len(result),
            scored[-1][0] if scored else 0.0,
            scored[0][0] if scored else 0.0,
        )
        return result

    except Exception as e:
        logger.error("Cross-encoder scoring failed: %s. Falling back to RRF order.", e)
        return chunks[:top_k]


# ──────────────────────────────────────────────
#  Stage 1: Dense + Sparse + RRF (unchanged core)
# ──────────────────────────────────────────────

def _dense_search(store: IndexStore, query: str, top_k: int) -> list[tuple[int, float]]:
    """Return (chunk_index, score) pairs from FAISS."""
    if store.faiss_index is None:
        return []
    query_vec = store.encoder.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")
    scores, indices = store.faiss_index.search(query_vec, top_k)
    results: list[tuple[int, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            results.append((int(idx), float(score)))
    return results


def _sparse_search(store: IndexStore, query: str, top_k: int) -> list[tuple[int, float]]:
    """Return (chunk_index, score) pairs from BM25."""
    if store.bm25 is None:
        return []
    tokenized_query = query.lower().split()
    scores = store.bm25.get_scores(tokenized_query)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(idx, float(s)) for idx, s in ranked[:top_k] if s > 0.0]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked lists using RRF.

    score(doc) = sum over lists of 1 / (k + rank(doc))
    """
    rrf_scores: dict[int, float] = {}
    for ranked_list in ranked_lists:
        for rank, (doc_idx, _original_score) in enumerate(ranked_list, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    store: IndexStore,
    query: str,
    top_k: int = 10,
    rrf_k: int = 60,
    rerank: bool = True,
    rerank_top_k: int = 5,
) -> list[TextChunk]:
    """Two-stage hybrid search.

    Stage 1: FAISS + BM25 → RRF → top 25 candidates
    Stage 2: BGE cross-encoder → top rerank_top_k (default 5)

    If rerank=False or reranker unavailable, returns Stage 1 results
    truncated to top_k.
    """
    # Stage 1: fetch broad candidates
    candidate_k = 15  # Balance between recall and reranker speed

    dense_results = _dense_search(store, query, candidate_k)
    sparse_results = _sparse_search(store, query, candidate_k)

    fused = reciprocal_rank_fusion([dense_results, sparse_results], k=rrf_k)

    # Materialize top 25 candidate chunks
    candidates: list[TextChunk] = []
    seen_ids: set[str] = set()
    for idx, score in fused[:candidate_k]:
        if 0 <= idx < len(store.chunks):
            chunk = deepcopy(store.chunks[idx])
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            chunk.score = score
            candidates.append(chunk)

    logger.info(
        "Stage 1 [%s]: dense=%d, sparse=%d → %d RRF candidates",
        query[:50],
        len(dense_results),
        len(sparse_results),
        len(candidates),
    )

    # Stage 2: cross-encoder re-ranking
    if rerank and len(candidates) > rerank_top_k:
        final = rerank_chunks(query, candidates, top_k=rerank_top_k)
    else:
        final = candidates[:top_k]

    return final
