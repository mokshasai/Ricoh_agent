"""Build, save, and load FAISS (dense) + BM25 (sparse) indices."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from models import TextChunk

logger = logging.getLogger(__name__)


class IndexStore:
    """Holds both dense (FAISS) and sparse (BM25) indices plus the chunk registry."""

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ):
        self.embedding_model_name = embedding_model_name
        self._encoder: SentenceTransformer | None = None
        self.faiss_index: faiss.IndexFlatIP | None = None
        self.bm25: BM25Okapi | None = None
        self.chunks: list[TextChunk] = []
        self._tokenized_corpus: list[list[str]] = []

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.embedding_model_name)
        return self._encoder

    # ── Build ──

    def build(self, chunks: list[TextChunk]) -> None:
        """Build both indices from a list of TextChunks."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        self.chunks = chunks
        texts = [c.text for c in chunks]

        # Dense embeddings
        logger.info(f"Encoding {len(texts)} chunks with {self.embedding_model_name}...")
        embeddings = self.encoder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)
        logger.info(f"FAISS index built: {self.faiss_index.ntotal} vectors, dim={dim}")

        # Sparse tokenized corpus
        self._tokenized_corpus = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(self._tokenized_corpus)
        logger.info("BM25 index built")

    # ── Persist / Load ──

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        # FAISS
        faiss.write_index(self.faiss_index, str(index_dir / "faiss.index"))
        # BM25 + tokenized corpus
        with open(index_dir / "bm25.pkl", "wb") as f:
            pickle.dump((self.bm25, self._tokenized_corpus), f)
        # Chunks metadata
        with open(index_dir / "chunks.json", "w") as f:
            json.dump([c.model_dump() for c in self.chunks], f)
        logger.info(f"Index saved to {index_dir}")

    def load(self, index_dir: Path) -> None:
        # FAISS
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        # BM25
        with open(index_dir / "bm25.pkl", "rb") as f:
            self.bm25, self._tokenized_corpus = pickle.load(f)
        # Chunks
        with open(index_dir / "chunks.json") as f:
            raw = json.load(f)
        self.chunks = [TextChunk.model_validate(r) for r in raw]
        logger.info(
            f"Index loaded from {index_dir}: {len(self.chunks)} chunks, "
            f"FAISS={self.faiss_index.ntotal} vectors"
        )

    def exists(self, index_dir: Path) -> bool:
        return all(
            (index_dir / name).exists()
            for name in ("faiss.index", "bm25.pkl", "chunks.json")
        )
