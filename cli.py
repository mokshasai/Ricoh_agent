"""CLI tool to test the agentic pipeline directly."""

import asyncio
import sys
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

from config import settings
from preprocessing.indexer import IndexStore
from preprocessing.loader import load_all_documents
from preprocessing.chunker import chunk_all_documents
from agent.pipeline import AgenticPipeline


def build_or_load_index() -> IndexStore:
    store = IndexStore(embedding_model_name=settings.embedding_model)
    if store.exists(settings.index_dir):
        print(f"[*] Loading index from {settings.index_dir}...")
        store.load(settings.index_dir)
        return store

    print(f"[*] Building index from {settings.data_dir}...")
    docs = load_all_documents(settings.data_dir)
    if not docs:
        print(f"[!] No documents found in {settings.data_dir}. Exiting.")
        sys.exit(1)

    chunks = chunk_all_documents(docs, settings.chunk_size, settings.chunk_overlap)
    store.build(chunks)
    store.save(settings.index_dir)
    return store


async def main():
    store = build_or_load_index()
    pipeline = AgenticPipeline(store)

    print(f"\n{'='*60}")
    print("Ricoh Agentic RAG — CLI Mode")
    print(f"Chunks: {len(store.chunks)} | Provider: {settings.llm_provider} | Model: {settings.active_model_name}")
    print(f"{'='*60}\n")

    # If a query was passed as arg
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Enter your question: ").strip()

    if not query:
        print("No query provided. Exiting.")
        return

    print(f"\n[Query] {query}")
    print("-" * 40)

    state = await pipeline.run(query)

    # Print reasoning trace
    print("\n=== REASONING TRACE ===")
    for trace in state.traces:
        print(f"  [{trace.step.value.upper()}] {trace.message}")

    # Print answer
    print(f"\n=== FINAL ANSWER (confidence: {state.confidence:.2f}) ===")
    print(state.final_answer)

    # Print sources
    print("\n=== TOP SOURCES ===")
    seen = set()
    for chunk in sorted(state.all_retrieved_chunks, key=lambda c: c.score, reverse=True)[:10]:
        key = f"{chunk.metadata.document_name}:{chunk.metadata.section_heading}"
        if key in seen:
            continue
        seen.add(key)
        print(f"  - {chunk.metadata.document_name} | {chunk.metadata.section_heading} | Page {chunk.metadata.page_number}")


if __name__ == "__main__":
    asyncio.run(main())
