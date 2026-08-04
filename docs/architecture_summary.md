# Architecture Summary

## System Overview

The Ricoh Agentic RAG System is a multi-step reasoning AI assistant that answers technical troubleshooting questions using only approved Ricoh documentation. It goes beyond simple retrieve-and-generate by implementing a self-correcting state machine with iterative retrieval, LLM-driven tool selection, and verification-based hallucination control.

```
┌──────────────────────┐     ┌─────────────────────────────────────────────────┐
│  Dataset & Indexing   │     │          Agentic Reasoning Loop                 │
│                       │     │                                                 │
│ Ricoh IM C3000 (HTML) │     │  User Query                                     │
│ Global Manual (HTML)  │     │      │                                          │
│ Software Hub (PDFs)   │     │      ▼                                          │
│         │             │     │  Step 0: Query Enhancement                      │
│         ▼             │     │      │                                          │
│  Document Loading     │     │  Step 1: Decompose → Sub-questions              │
│  & Chunking           │     │      │                                          │
│  (PyMuPDF, BS4, docx) │     │  ┌──►│  TOOL SELECTION (LLM decides)           │
│  800 tok / 200 overlap │     │  │   ▼                                          │
│         │             │     │  │  Step 2: Retrieve (hybrid/semantic/keyword)   │
│         ▼             │     │  │   │                                          │
│  Embedding & Indexing │     │  │  Step 3: Entity Extraction & Evidence Check  │
│  SentenceTransformers │     │  │   │                                          │
│  all-MiniLM-L6-v2    │     │  │   ▼                                          │
│         │             │     │  │  Sufficient? ──No──► Step 4: Refine ──┐      │
│         ▼             │     │  │   │                                   │      │
│  FAISS Index (Dense)  │     │  │  Yes (max 3 iterations)  ◄───────────┘      │
│  BM25 Index (Sparse)  │     │  │   │                                          │
│                       │     │  │  Step 5: Synthesize with Citations            │
│                       │     │  │   │                                          │
│                       │     │  │  Step 6: Verify Against Sources              │
│                       │     │  │   │                                          │
│                       │     │  │  Pass? ──No──► Loop back (max 3x)           │
│                       │     │  │   │                                          │
│                       │     │  │  Yes → Final Answer                          │
│                       │     │  │  OR max iterations → "Insufficient Evidence" │
└──────────────────────┘     └─────────────────────────────────────────────────┘
```

## Retrieval Strategy

**Hybrid Search with Reciprocal Rank Fusion (RRF):**

The system runs two parallel search paths for every query:

1. **Dense (FAISS):** Encodes the query with `all-MiniLM-L6-v2`, searches the FAISS inner-product index, returns top-K semantically similar chunks.

2. **Sparse (BM25):** Tokenizes the query and scores all chunks using BM25Okapi. Captures exact token matches critical for error codes (SC-542) and property names.

3. **Fusion (RRF):** Both ranked lists are fused using `score(doc) = Σ 1/(k + rank)` with k=60. This is score-agnostic — it works despite FAISS and BM25 producing incompatible score scales.

**Dynamic retrieval sizing:** On iteration 1, top_k=10. On iteration 2, top_k=15. On iteration 3, top_k=20. This progressively broadens the search when initial results are insufficient.

## Agent Workflow

The pipeline follows 8 steps enforced as a state machine:

| Step | Action | Tool(s) Used | Output |
|------|--------|-------------|--------|
| 0 | Query Enhancement | LLM | Fixed typos, expanded acronyms |
| 1 | Decomposition | LLM | 1-4 sub-questions |
| TS | Tool Selection | LLM | Chooses retrieval mode |
| 2 | Retrieval | FAISS/BM25/Hybrid | Ranked chunks with metadata |
| 3 | Analysis | LLM + Entity Extraction | Entities, evidence sufficiency |
| 4 | Refinement (if needed) | Query Rewriter | Refined sub-questions |
| 5 | Synthesis | LLM | Draft answer with citations |
| 6 | Verification | LLM | Verified=true/false |
| 7 | Output / Fallback | — | Final answer or "Insufficient Evidence" |

**Tool Selection** occurs at 3 points: post-planning, pre-retrieval (each iteration), and pre-synthesis. The LLM examines the current state and chooses from 7 available tools: `hybrid_search`, `semantic_search`, `keyword_search`, `query_rewriter`, `entity_extractor`, `summarizer`, `verifier`.

**State Management:** A mutable `AgentState` Pydantic model carries all intermediate data (enhanced query, sub-questions, retrieved chunks, entities, draft answer, traces) through the pipeline. Every decision is logged as a `ReasoningTrace` and exposed to the frontend.

## Citation Method

Every factual claim in the final answer includes an inline citation:

```
[Source: DocumentName, Section: SectionName, Page: PageNumber]
```

**How citations are generated:**
1. Every text chunk carries `ChunkMetadata` (document_name, section_heading, page_number) from document loading
2. The synthesis prompt explicitly instructs the LLM to append citations after every factual sentence
3. The verification step checks that cited documents exist in the retrieved chunks

**Fallback:** If evidence is insufficient or verification fails after 3 iterations, the system outputs: *"Insufficient Evidence: Cannot Provide Answer. The provided documentation does not contain enough verified information."*

## Technology Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Backend | FastAPI (Python 3.11+) | Async, fast, auto-generated API docs |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` | Fast encoding, good quality, 384 dims |
| Dense Index | FAISS `IndexFlatIP` | No server dependency, exact search, fast for <100K vectors |
| Sparse Index | rank-bm25 (BM25Okapi) | In-memory, no infrastructure needed |
| LLM | Swappable: Gemini / OpenAI / Ollama | Provider abstraction via env variable |
| Document Loading | PyMuPDF (PDF), BeautifulSoup (HTML), python-docx (DOCX) | Metadata preservation |
| Frontend | Single-page HTML/CSS/JS | Lightweight, no build step |
| Configuration | Pydantic Settings | Type-safe, env-file driven |
