# Modeling & AI Strategy

## 1. Overall Architecture Decision: Agentic RAG (Not Simple RAG)

**Choice:** Multi-step state machine with iterative retrieval, LLM-driven tool selection, and self-verification.

**Why not simple RAG?** Simple retrieve-then-generate fails on the core test questions. Example: "How much RAM does the primary server need if I will be doing document-level processing?" requires:
1. Finding the system requirements section
2. Finding the document-level processing configuration section
3. Cross-referencing the two to determine the specific RAM requirement for that mode

A single retrieval pass often surfaces one but not both. The iterative loop with entity extraction catches the missing piece on pass 2.

**Alternatives considered:**

| Approach | Why rejected |
|----------|-------------|
| Simple RAG (single retrieve → generate) | Fails on multi-hop questions; no self-correction |
| Graph RAG (knowledge graph) | Overkill for the dataset size; requires entity/relation extraction upfront which is brittle on technical manuals |
| Fine-tuned model on Ricoh docs | Loses traceability (no citations); requires retraining when docs update; hallucination risk increases |
| ReAct agent (LangChain-style) | Viable but over-abstracted; we need tighter control over the retrieval loop than a generic agent framework provides |

## 2. Retrieval Strategy: Hybrid Search with RRF

### Dense Retrieval: FAISS with SentenceTransformers

**Model:** `all-MiniLM-L6-v2` (384-dimensional embeddings)

**Why this model:**
- Optimized for semantic similarity search
- 384 dimensions — small enough for fast FAISS search, large enough for meaningful separation
- Trained on 1B+ sentence pairs — generalizes well to technical text
- 5x faster than `all-mpnet-base-v2` with <2% quality loss on retrieval benchmarks

**Why FAISS over alternatives:**

| Vector Store | Why chosen / rejected |
|-------------|----------------------|
| **FAISS (chosen)** | No server dependency, runs in-process, persists to disk, supports exact inner-product search. Ideal for PoC with <100K chunks. |
| ChromaDB | Adds unnecessary client/server complexity for our scale. Better for multi-user production. |
| Pinecone | Cloud-hosted = data sovereignty violation. The requirement mandates local-only data. |
| Weaviate | Full-featured but heavy. We don't need its schema or multi-tenancy features. |
| Qdrant | Good but FAISS is simpler for our use case with no filtering requirements. |

**Index type:** `IndexFlatIP` (exact inner product). For <100K vectors, brute-force exact search is fast enough (<50ms). Approximate methods (IVF, HNSW) add complexity without measurable benefit at this scale.

### Sparse Retrieval: BM25

**Why BM25 is critical:** Technical documentation contains exact identifiers — error codes like `SC-542`, property names like `EnableAfterRestart`, software names like `FusionPro` — that semantic search often misses because embeddings encode meaning, not exact tokens.

Example: Searching "SC-542 error" with dense search alone may return chunks about "service codes" or "error handling" generically. BM25 finds the exact chunk containing "SC-542" because it matches the token directly.

**Implementation:** `rank-bm25` (BM25Okapi variant) with simple whitespace tokenization. Production would use proper tokenization (spaCy or NLTK), but for technical manuals where most terms are space-delimited, this works.

**Why not Elasticsearch:** Elasticsearch is the production choice for BM25 at scale — it adds inverted indexing, tokenization pipelines, and distributed search. For a PoC with <100K chunks running locally, `rank-bm25` in-memory achieves the same ranking quality with zero infrastructure. The retrieval interface is isolated, so swapping to Elasticsearch is a config change, not a rewrite.

### Fusion: Reciprocal Rank Fusion (RRF)

**Formula:** `score(doc) = Σ 1 / (k + rank(doc))` across ranked lists, with `k=60` (standard default from the original RRF paper by Cormack et al., 2009).

**Why RRF over alternatives:**

| Fusion method | Pros | Cons | Our choice |
|---------------|------|------|------------|
| **RRF (chosen)** | Score-agnostic (works across different score scales), no tuning needed, proven effective | Loses magnitude information | ✓ Best for combining FAISS cosine scores with BM25 TF-IDF scores which are on completely different scales |
| Linear combination | Simple | Requires score normalization + weight tuning; FAISS scores ∈ [0,1] while BM25 ∈ [0,∞) | Rejected — would need per-query normalization |
| Learned fusion | Can outperform RRF | Requires labeled relevance data we don't have | Rejected — no training data |
| CombMNZ | Good theoretical properties | Requires all systems to score all documents | Rejected — BM25 only scores non-zero matches |

## 3. Chunking Strategy

**Parameters:** 800 tokens / 200 token overlap

**Why 800 tokens:**
- Technical manuals contain numbered procedures (step 1, step 2, ...) that span 400-1000 tokens
- 800 tokens captures most complete procedures without splitting mid-step
- Smaller chunks (256-512) frequently sever step-by-step instructions, losing coherence
- Larger chunks (1500+) dilute relevance — the embedding represents too much mixed content

**Why 200 token overlap:**
- Ensures no information is lost at chunk boundaries
- A sentence referencing "the step above" at the boundary of chunk N will appear in both chunk N and chunk N+1
- 25% overlap ratio is standard practice for technical documents (higher than the 10-15% used for prose)

**Splitting logic:**
1. Split on paragraph boundaries first (double newline)
2. If a paragraph exceeds 800 tokens, fall back to sentence splitting
3. Overlap is constructed from trailing paragraphs, not by character slicing — this preserves logical units

**Alternatives evaluated:**

| Chunk size | Result on test questions |
|------------|------------------------|
| 256 tokens | Steps split across chunks; synthesis requires 15+ chunks → context window bloat |
| 512 tokens | Better but still splits long procedures; "How do I create a workflow?" missed steps |
| 800 tokens (chosen) | Complete procedures in most chunks; 25 chunks fits comfortably in context |
| 1500 tokens | Too coarse; retrieval precision drops because chunks contain unrelated content |

## 4. LLM Strategy

### Model Selection

**Primary:** Gemini 2.0 Flash (default) — fast, cheap, good at structured JSON output.

**The system is model-agnostic by design.** The `llm/provider.py` abstraction means switching between OpenAI GPT-4o, Gemini 2.0 Flash, or a local Ollama model requires changing one environment variable. This is deliberate because:
- Hackathon environments may have different API access
- Production may require on-premise (Ollama) for data sovereignty
- Cost/latency tradeoffs differ by use case

### Prompt Engineering Strategy

Every LLM interaction uses a structured prompt with explicit constraints:

1. **Query Enhancement:** Fixes typos, expands acronyms (RPD → Ricoh ProcessDirector). Responds in JSON format with `enhanced_query` and `detected_acronyms` fields.

2. **Decomposition:** Breaks complex questions into 1-4 sub-questions tagged by focus area (hardware/software/error_code/configuration). JSON output enforced.

3. **Analysis:** Given retrieved chunks + a sub-question, extracts entities and judges evidence sufficiency. Returns `sufficient_evidence: true/false` which gates the pipeline flow.

4. **Synthesis:** The most critical prompt. Explicit instructions:
   - ONLY use provided evidence
   - Cite EVERY factual claim in `[Source: X, Section: Y, Page: Z]` format
   - State "Insufficient evidence" for gaps
   - Never invent information

5. **Verification:** Cross-examines the draft against raw source chunks. Returns `verified: true/false` with specific issues list. This is the hallucination guardrail.

**All prompts return JSON.** The LLM provider includes a 3-tier JSON parser (direct parse → markdown fence extraction → brace extraction → raw text fallback) because LLMs occasionally wrap JSON in markdown or add preamble text.

### Grounding Method

The system is grounded through three mechanisms:
1. **Context injection:** The LLM only sees retrieved chunks, never its own knowledge
2. **Citation enforcement:** The synthesis prompt structurally requires citations
3. **Verification loop:** The verifier prompt cross-checks the draft against the same chunks

### Known Limitations

1. **Verification is self-referential.** The same LLM that wrote the draft verifies it. A more robust system would use a different model or a deterministic checker (e.g., string matching citations against chunk metadata).

2. **No re-ranking.** Retrieved chunks are scored by RRF but not re-ranked by a cross-encoder. Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` as a re-ranker between retrieval and synthesis would improve precision.

3. **Query refinement is heuristic.** The current refinement appends extracted entities to the query string. A better approach would use the LLM to reformulate the entire query based on what was found and what's still missing.

4. **Single-turn only.** The system does not support follow-up questions or conversation context. Each query is independent.

## 5. Tool Selection Strategy

The flowchart mandates LLM-driven tool selection at 4 decision points. Our implementation:

**Available tools:** `hybrid_search`, `semantic_search`, `keyword_search`, `query_rewriter`, `entity_extractor`, `summarizer`, `verifier`

**Selection logic:** The LLM receives the current agent state (phase, iteration count, evidence gathered, entities found) and selects 1-3 tools. Deterministic fallbacks ensure the pipeline never stalls if tool selection produces invalid output.

**Why not hardcoded routing?** The test questions vary significantly:
- "What is the command to shut down RPD?" → Best served by `keyword_search` (exact command match)
- "How do I create a workflow?" → Best served by `semantic_search` (conceptual match)
- "Does RPD work with FusionPro?" → Best served by `hybrid_search` (needs both keyword "FusionPro" and semantic "integration/compatibility")

Dynamic tool selection lets the agent adapt its retrieval strategy per query, which is exactly what the flowchart's "Tool Selection" boxes represent.
