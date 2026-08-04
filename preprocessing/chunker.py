"""Chunking engine: splits pages into overlapping chunks while preserving metadata."""

from __future__ import annotations

import logging
import re

import tiktoken

from models import ChunkMetadata, TextChunk
from preprocessing.loader import LoadedDocument, RawPage

logger = logging.getLogger(__name__)

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text, disallowed_special=()))


def _split_text_by_tokens(
    text: str,
    max_tokens: int = 800,
    overlap_tokens: int = 200,
) -> list[str]:
    """Split text into chunks respecting token limits and paragraph boundaries."""
    # Try to split on paragraph boundaries first
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_len = _count_tokens(para)

        # If single paragraph exceeds max, split by sentences
        if para_len > max_tokens:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                # Keep overlap
                overlap_text = _build_overlap(current_parts, overlap_tokens)
                current_parts = [overlap_text] if overlap_text else []
                current_len = _count_tokens(overlap_text) if overlap_text else 0

            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent_len = _count_tokens(sent)
                if current_len + sent_len > max_tokens and current_parts:
                    chunks.append(" ".join(current_parts))
                    overlap_text = _build_overlap(current_parts, overlap_tokens)
                    current_parts = [overlap_text] if overlap_text else []
                    current_len = _count_tokens(overlap_text) if overlap_text else 0
                current_parts.append(sent)
                current_len += sent_len
        elif current_len + para_len > max_tokens and current_parts:
            chunks.append("\n\n".join(current_parts))
            overlap_text = _build_overlap(current_parts, overlap_tokens)
            current_parts = [overlap_text] if overlap_text else []
            current_len = _count_tokens(overlap_text) if overlap_text else 0
            current_parts.append(para)
            current_len += para_len
        else:
            current_parts.append(para)
            current_len += para_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return [c.strip() for c in chunks if c.strip()]


def _build_overlap(parts: list[str], overlap_tokens: int) -> str:
    """Take trailing text from parts up to overlap_tokens."""
    result: list[str] = []
    total = 0
    for part in reversed(parts):
        part_len = _count_tokens(part)
        if total + part_len > overlap_tokens:
            break
        result.insert(0, part)
        total += part_len
    return "\n\n".join(result)


def chunk_page(page: RawPage, max_tokens: int = 800, overlap_tokens: int = 200) -> list[TextChunk]:
    """Chunk a single RawPage into TextChunks with full metadata."""
    text_chunks = _split_text_by_tokens(page.text, max_tokens, overlap_tokens)
    return [
        TextChunk(
            text=t,
            metadata=ChunkMetadata(
                document_name=page.document_name,
                section_heading=page.section_heading,
                page_number=page.page_number,
                chunk_index=i,
                source_path=page.source_path,
                file_type=page.file_type,
            ),
        )
        for i, t in enumerate(text_chunks)
    ]


def chunk_document(doc: LoadedDocument, max_tokens: int = 800, overlap_tokens: int = 200) -> list[TextChunk]:
    """Chunk an entire loaded document."""
    chunks: list[TextChunk] = []
    for page in doc.pages:
        chunks.extend(chunk_page(page, max_tokens, overlap_tokens))
    logger.info(f"Chunked '{doc.document_name}': {len(chunks)} chunks")
    return chunks


def chunk_all_documents(docs: list[LoadedDocument], max_tokens: int = 800, overlap_tokens: int = 200) -> list[TextChunk]:
    """Chunk all loaded documents."""
    all_chunks: list[TextChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, max_tokens, overlap_tokens))
    logger.info(f"Total chunks across all documents: {len(all_chunks)}")
    return all_chunks
