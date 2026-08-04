"""Feedback-Driven Few-Shot Cache (HITL).

Stores upvoted (query, answer) pairs in a local JSON file.
On new queries, performs cosine similarity search against stored queries
to find relevant past answers for dynamic few-shot injection.

Uses the same SentenceTransformer encoder already loaded for FAISS —
no additional model overhead.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = Path("feedback_cache.json")
SIMILARITY_THRESHOLD = 0.75  # Minimum cosine similarity to consider a past answer relevant


class FeedbackEntry:
    """A single upvoted Q&A pair."""

    def __init__(
        self,
        query_id: str,
        query: str,
        answer: str,
        timestamp: float,
        embedding: list[float] | None = None,
    ) -> None:
        self.query_id = query_id
        self.query = query
        self.answer = answer
        self.timestamp = timestamp
        self.embedding = embedding

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "answer": self.answer,
            "timestamp": self.timestamp,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeedbackEntry:
        return cls(
            query_id=d["query_id"],
            query=d["query"],
            answer=d["answer"],
            timestamp=d.get("timestamp", 0.0),
            embedding=d.get("embedding"),
        )


class FeedbackCache:
    """Persistent cache of upvoted answers for HITL few-shot injection."""

    def __init__(self, cache_path: Path | str = DEFAULT_CACHE_PATH) -> None:
        self.cache_path = Path(cache_path)
        self.entries: list[FeedbackEntry] = []
        self._encoder: Any = None
        self._load()

    def _load(self) -> None:
        """Load cache from disk."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r") as f:
                    data = json.load(f)
                self.entries = [FeedbackEntry.from_dict(d) for d in data]
                logger.info("Loaded %d feedback entries from %s", len(self.entries), self.cache_path)
            except Exception as e:
                logger.warning("Failed to load feedback cache: %s", e)
                self.entries = []
        else:
            self.entries = []

    def _save(self) -> None:
        """Persist cache to disk."""
        try:
            with open(self.cache_path, "w") as f:
                json.dump([e.to_dict() for e in self.entries], f, indent=2)
        except Exception as e:
            logger.error("Failed to save feedback cache: %s", e)

    def _get_encoder(self) -> Any:
        """Lazy-load SentenceTransformer (reuses the same model as FAISS indexing)."""
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
                from config import settings

                self._encoder = SentenceTransformer(settings.embedding_model)
            except Exception as e:
                logger.warning("Cannot load encoder for feedback cache: %s", e)
        return self._encoder

    def _embed(self, text: str) -> list[float] | None:
        """Encode text to embedding vector."""
        encoder = self._get_encoder()
        if encoder is None:
            return None
        try:
            vec = encoder.encode([text], normalize_embeddings=True)[0]
            return vec.tolist()
        except Exception:
            return None

    def add_feedback(
        self,
        query_id: str,
        query: str,
        answer: str,
        is_helpful: bool,
    ) -> bool:
        """Record feedback. Only stores upvoted answers.

        Returns True if the entry was stored.
        """
        if not is_helpful:
            logger.info("Negative feedback for %s — not caching.", query_id)
            return False

        # Deduplicate by query_id
        for existing in self.entries:
            if existing.query_id == query_id:
                logger.info("Duplicate feedback for %s — skipping.", query_id)
                return False

        embedding = self._embed(query)

        entry = FeedbackEntry(
            query_id=query_id,
            query=query,
            answer=answer,
            timestamp=time.time(),
            embedding=embedding,
        )
        self.entries.append(entry)
        self._save()
        logger.info("Cached upvoted answer for query_id=%s (%d total entries)", query_id, len(self.entries))
        return True

    def find_similar(
        self,
        query: str,
        top_k: int = 1,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[FeedbackEntry]:
        """Find past upvoted answers similar to the current query.

        Uses cosine similarity between query embeddings.
        Returns entries above the similarity threshold, sorted by score desc.
        """
        if not self.entries:
            return []

        query_emb = self._embed(query)
        if query_emb is None:
            return []

        query_vec = np.array(query_emb, dtype=np.float32)
        scored: list[tuple[float, FeedbackEntry]] = []

        for entry in self.entries:
            if entry.embedding is None:
                continue
            entry_vec = np.array(entry.embedding, dtype=np.float32)
            # Cosine similarity (vectors are already normalized)
            sim = float(np.dot(query_vec, entry_vec))
            if sim >= threshold:
                scored.append((sim, entry))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = [entry for _, entry in scored[:top_k]]
        if results:
            logger.info(
                "Found %d similar past answer(s) for '%s...' (best sim=%.3f)",
                len(results),
                query[:40],
                scored[0][0],
            )
        return results

    def format_as_few_shot(self, entries: list[FeedbackEntry]) -> str:
        """Format past answers into a few-shot injection block."""
        if not entries:
            return ""

        parts: list[str] = [
            "=== RELEVANT PAST ANSWER (upvoted by a previous user) ===",
            "Use this as a reference for tone, format, and citation style.",
            "You MUST still verify all facts against the current evidence — do not blindly copy.",
            "",
        ]
        for i, entry in enumerate(entries, 1):
            parts.append(f"Past Question: {entry.query}")
            parts.append(f"Past Answer:\n{entry.answer}")
            if i < len(entries):
                parts.append("---")

        parts.append("=== END PAST ANSWER ===")
        return "\n".join(parts)


# Module-level singleton
_feedback_cache: FeedbackCache | None = None


def get_feedback_cache() -> FeedbackCache:
    """Get or create the module-level feedback cache singleton."""
    global _feedback_cache
    if _feedback_cache is None:
        _feedback_cache = FeedbackCache()
    return _feedback_cache
