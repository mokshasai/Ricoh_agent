"""Pre-build the FAISS + BM25 index from documents in data/."""

import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

from config import settings
from preprocessing.indexer import IndexStore
from preprocessing.loader import load_all_documents
from preprocessing.chunker import chunk_all_documents


def main():
    data_dir = settings.data_dir
    index_dir = settings.index_dir

    if not data_dir.exists():
        print(f"[!] Data directory '{data_dir}' does not exist.")
        sys.exit(1)

    print(f"[*] Loading documents from {data_dir}...")
    docs = load_all_documents(data_dir)
    print(f"[*] Loaded {len(docs)} documents.")

    for d in docs:
        print(f"    - {d.document_name} ({d.file_type}): {len(d.pages)} pages/sections")

    if not docs:
        print("[!] No documents found. Exiting.")
        sys.exit(1)

    print(f"\n[*] Chunking (size={settings.chunk_size}, overlap={settings.chunk_overlap})...")
    chunks = chunk_all_documents(docs, settings.chunk_size, settings.chunk_overlap)
    print(f"[*] Total chunks: {len(chunks)}")

    print(f"\n[*] Building index (embedding model: {settings.embedding_model})...")
    store = IndexStore(embedding_model_name=settings.embedding_model)
    store.build(chunks)

    print(f"\n[*] Saving index to {index_dir}...")
    store.save(index_dir)
    print("[✓] Index built and saved successfully.")


if __name__ == "__main__":
    main()
