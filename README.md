# Ricoh Agentic RAG System for Technical Support

> An AI-powered, multi-step reasoning system that answers Ricoh technical support questions with grounded, cited evidence from official documentation — never hallucinating, never guessing.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Why We Chose This Problem](#2-why-we-chose-this-problem)
3. [Solution Overview](#3-solution-overview)
4. [Architecture Explanation](#4-architecture-explanation)
5. [Data Preprocessing Explanation](#5-data-preprocessing-explanation)
6. [Modeling & AI Strategy](#6-modeling--ai-strategy)
7. [Evaluation Metrics & Results](#7-evaluation-metrics--results)
8. [Business Impact & Actionability](#8-business-impact--actionability)
9. [How to Run the Project](#9-how-to-run-the-project)
10. [Compliance Statement](#10-compliance-statement)

---

## 1. Problem Statement

Ricoh manufactures industrial printers, multi-function printers (MFPs), and enterprise document workflow software such as Ricoh ProcessDirector (RPD). Their technical documentation spans hundreds of pages across multiple manuals — covering different product models (IM C3000, Pro C5300), different software versions, different operating systems, and different hardware configurations.

**The core problem:** When a technician or customer encounters an error (e.g., SC-542), a configuration question (e.g., "What property enables printers after restart?"), or a procedural question (e.g., "How do I create a workflow?"), they must manually search through multiple PDFs and HTML manuals to find the answer. This is slow, error-prone, and often results in wrong procedures being applied to the wrong hardware model.

**Why traditional search fails here:**

- **Vocabulary mismatch:** Users ask "How do I fix a paper jam?" but the manual says "Clearing media misfeed in the fuser transport path." Keyword search misses this entirely.
- **Cross-document contradictions:** The IM C3000 paper jam procedure says "open the front cover" while the Pro C5300 says "power off and wait 10 minutes." Blindly merging these instructions is dangerous — wrong procedures could cause burns or equipment damage.
- **Exact code matching:** Error codes like SC-542 or property names like `EnableAfterRestart` require exact keyword matching, but semantic search may return conceptually similar but wrong results.
- **Accountability requirement:** Every answer must cite its exact source (document name, section, page number) so a technician can verify the procedure before performing it on expensive equipment.
- **Hallucination risk:** A generic LLM will confidently fabricate plausible-sounding but incorrect technical steps. In industrial support, hallucinated instructions can cause physical harm or equipment destruction.

**What we need to build:** An AI system that retrieves the right evidence from the right documents, reasons over it correctly, detects when documents contradict each other, and generates grounded answers with inline citations — admitting uncertainty instead of fabricating answers.

---

## 2. Why We Chose This Problem

We chose this problem because it represents a real, high-stakes application of RAG where getting the answer wrong has tangible consequences — not just a bad user experience, but potential equipment damage, safety hazards, and costly service calls.

**Key reasons:**

- **Real-world impact:** Ricoh's global support infrastructure handles millions of queries annually. Even a 10% improvement in first-call resolution saves significant time and cost.
- **Technical depth:** The problem requires solving multiple hard sub-problems simultaneously: hybrid retrieval (keyword + semantic), cross-document reasoning, contradiction detection, citation enforcement, and hallucination prevention. This is not a toy demo — it requires production-grade engineering.
- **Multi-document reasoning:** Unlike simple QA where answers come from a single passage, Ricoh questions often require synthesizing information from 2-3 documents while keeping track of which information came from where. This is exactly the use case where naive RAG fails and agentic RAG excels.
- **Domain specificity:** General-purpose chatbots fail on Ricoh-specific terminology (RPD, SC codes, ProcessDirector, MFP). The system must handle domain-specific acronyms, error codes, model numbers, and configuration property names.
- **Safety-critical context:** Unlike recreational or informational chatbots, a wrong answer here can result in a technician performing an incorrect procedure on energized industrial equipment. The system must be honest about its uncertainty.

---

## 3. Solution Overview

We built an **Agentic Retrieval-Augmented Generation (RAG)** system — an AI that doesn't just search and answer, but *plans, retrieves, analyzes, iterates, synthesizes, and verifies* before responding.

**What makes this different from basic RAG:**

| Aspect | Basic RAG | Our Agentic RAG |
|--------|-----------|-----------------|
| Search | Single retrieval pass | Iterative: up to 2 passes with query refinement |
| Search type | Semantic only | Hybrid (FAISS + BM25 + RRF) + cross-encoder reranking |
| Planning | None | Query enhancement, decomposition into sub-questions |
| Tool selection | Fixed | 4 rule-based selection points (keyword/semantic/hybrid) |
| Contradiction handling | None | Cross-document conflict detection and transparent reporting |
| Citations | Optional | Mandatory inline citations with document, section, page |
| Verification | None | LLM self-verification against source chunks |
| Failure handling | Generic answer | Explicit "Insufficient Evidence" with fallback |
| Learning | Static | HITL feedback cache — upvoted answers become future examples |

**The system in one sentence:** For each user query, the agent enhances the question, decomposes it into searchable sub-questions, selects the optimal search strategy per sub-question, retrieves and re-ranks evidence, checks for cross-document contradictions, synthesizes a cited answer using few-shot prompting, and verifies every claim against source documents — all within a 30-second time budget.

---

## 4. Architecture Explanation

The system has two pipelines: an **offline indexing pipeline** (runs once) and an **online agentic reasoning loop** (runs per query).

### 4.1 Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        OFFLINE: Document Ingestion Pipeline                  │
│                                                                             │
│  Ricoh Manuals ──► Loaders ──► Chunker ──► Embeddings ──► FAISS + BM25     │
│  (PDF/HTML/DOCX)   (3 types)   (800 tok    (MiniLM       Index              │
│                                 200 overlap) 384-dim)     (index_store/)     │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                     ONLINE: Agentic Reasoning Loop (per query)              │
│                                                                             │
│  User Query                                                                 │
│      │                                                                      │
│      ▼                                                                      │
│  ┌──────────────────────┐                                                   │
│  │ LLM Call 1:          │                                                   │
│  │ Enhance + Decompose  │──► Fix typos, expand acronyms, split into 1-3    │
│  │                      │    searchable sub-questions                       │
│  └──────────┬───────────┘                                                   │
│             ▼                                                               │
│  ┌──────────────────────┐                                                   │
│  │ Tool Selection       │──► Classify query: keyword / semantic / hybrid    │
│  │ [planning]           │    (rule-based, 0ms, no LLM call)                │
│  │ [decomposition]      │──► Classify each sub-question independently      │
│  └──────────┬───────────┘                                                   │
│             ▼                                                               │
│  ┌──────────────────────────────────────────┐                               │
│  │ ITERATIVE LOOP (max 2 iterations)        │                               │
│  │                                          │                               │
│  │  Tool Selection [retrieval] ◄──────────┐ │                               │
│  │       │                                │ │                               │
│  │       ▼                                │ │                               │
│  │  Hybrid Retrieval                      │ │                               │
│  │  (FAISS + BM25 + RRF)                 │ │                               │
│  │  + BGE Cross-Encoder Rerank (opt.)     │ │                               │
│  │       │                                │ │                               │
│  │       ▼                                │ │                               │
│  │  Entity Extraction (regex)             │ │                               │
│  │  SC codes, model numbers, commands     │ │                               │
│  │       │                                │ │                               │
│  │       ▼                                │ │                               │
│  │  ◆ Sufficient Evidence? ◆              │ │                               │
│  │  │ No ──► Refine queries ─────────────►┘ │                               │
│  │  │ Yes                                   │                               │
│  └──┼───────────────────────────────────────┘                               │
│     ▼                                                                       │
│  Tool Selection [synthesis]                                                 │
│     │                                                                       │
│     ▼                                                                       │
│  ┌──────────────────────┐                                                   │
│  │ LLM Call 2 (cond.):  │──► Only if chunks from 2+ documents              │
│  │ Conflict Detection   │    Flags contradictions, resolves by metadata     │
│  └──────────┬───────────┘                                                   │
│             ▼                                                               │
│  ┌──────────────────────┐                                                   │
│  │ LLM Call 3:          │──► Few-shot prompt with golden example            │
│  │ Synthesis            │    HITL examples injected if available            │
│  └──────────┬───────────┘                                                   │
│             ▼                                                               │
│  ┌──────────────────────────────────────────┐                               │
│  │ LLM Call 4 (conditional): Verification   │                               │
│  │                                          │                               │
│  │  ◆ Pass? ◆                               │                               │
│  │  │ No ──► Refine → Re-retrieve →         │                               │
│  │  │        Re-synthesize → Re-verify      │                               │
│  │  │ Yes                                   │                               │
│  └──┼───────────────────────────────────────┘                               │
│     ▼                                                                       │
│  Grounded Answer with Citations                                             │
│  [Source: DocumentName, Section: SectionName, Page: PageNumber]             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Project Structure

```
ricoh-agentic-rag/
├── run.py                          # Entry point — starts FastAPI server on port 8000
├── build_index.py                  # One-time: loads docs, chunks, embeds, saves index
├── cli.py                          # Terminal testing tool (no browser needed)
├── config.py                       # Centralized settings loaded from .env
├── models.py                       # Pydantic data models
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment config template
│
├── agent/                          # Agentic reasoning engine
│   ├── pipeline.py                 # 10-step state machine (flowchart-compliant)
│   ├── prompts.py                  # All LLM prompts (few-shot, conflict, verification)
│   ├── tools.py                    # Rule-based tool selection (7 tools, 4 points)
│   └── feedback_cache.py           # HITL feedback store for few-shot injection
│
├── api/main.py                     # FastAPI: /api/query, /api/feedback, /api/health
├── llm/provider.py                 # OpenAI, Gemini, Ollama — swappable via .env
│
├── preprocessing/                  # Document ingestion pipeline
│   ├── loader.py                   # PDF, HTML, DOCX loaders
│   ├── chunker.py                  # Section-aware chunking (800 tok, 200 overlap)
│   ├── indexer.py                  # FAISS + BM25 index build/save/load
│   └── entity_extractor.py         # Regex: SC codes, model numbers, commands
│
├── retrieval/hybrid.py             # FAISS+BM25+RRF → BGE cross-encoder reranker
├── frontend/index.html             # Chat UI (single file, dark theme)
│
├── evaluation/                     # Evaluation framework
│   ├── eval_harness.py             # 10 test cases, 6 metrics per question
│   ├── eval_models.py              # Pydantic eval schemas
│   ├── eda_analysis.py             # Dataset exploratory analysis
│   └── generate_dashboard.py       # Chart.js HTML dashboard
│
├── docs/                           # Documentation
│   ├── problem_framing.md
│   ├── modeling_strategy.md
│   ├── architecture_summary.md
│   └── ethical_ai.md
│
├── data/                           # Place Ricoh docs here (PDF, HTML, DOCX)
└── index_store/                    # Auto-generated index (after build_index.py)
```

### 4.3 Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Backend | FastAPI | Async-native, Pydantic integration, auto OpenAPI docs |
| Semantic search | FAISS (IndexFlatIP) | Fast in-memory vector search, no server needed |
| Keyword search | BM25 (rank_bm25) | Exact matching for error codes and model numbers |
| Rank fusion | Reciprocal Rank Fusion | Proven, no tuning needed |
| Cross-encoder | BAAI/bge-reranker-v2-m3 | SOTA reranker, handles long passages |
| Embeddings | all-MiniLM-L6-v2 | Fast, 384-dim, good general-purpose |
| LLM providers | Gemini / OpenAI / Ollama | Cloud or local, swap with one env var |
| Frontend | Vanilla HTML/CSS/JS | Zero build step, instant deployment |
| PDF parsing | PyMuPDF (fitz) | Fast, handles scanned and native PDFs |
| HTML parsing | BeautifulSoup + lxml | Robust section heading extraction |

---

## 5. Data Preprocessing Explanation

### 5.1 Document Loading

Three format-specific loaders extract text while preserving metadata:

| Format | Library | Metadata Extracted |
|--------|---------|-------------------|
| PDF | PyMuPDF (fitz) | Text per page, page numbers, document name |
| HTML | BeautifulSoup | Text per section, heading hierarchy (h1-h6) |
| DOCX | python-docx | Text per paragraph, heading styles |

Each loader produces a `LoadedDocument` with `RawPage` objects containing `text`, `page_number`, `section_heading`, and `document_name`. This metadata flows through the pipeline and appears in final citations.

### 5.2 Chunking Strategy

- **Chunk size:** ~800 tokens (EDA-driven — large enough for a complete 3-5 step procedure)
- **Overlap:** 200 tokens (prevents cutting sentences at boundaries)
- **Section boundary:** Chunks never cross section headings
- **Token counting:** tiktoken cl100k_base encoder

**Why 800 tokens?** EDA showed Ricoh procedure sections average 400-1200 tokens. 800 captures most complete procedures in a single chunk.

### 5.3 Entity Extraction

Regex-based extraction identifies domain-specific entities in retrieved chunks:

| Entity Type | Example | Search Impact |
|-------------|---------|---------------|
| SC codes | SC-542, SC 670 | #1 search target for error resolution |
| Model numbers | IM C3000, Pro C5300 | Determines which procedure applies |
| Property names | `EnableAfterRestart` | Configuration settings |
| CLI commands | `stopaiw`, `stoppd` | Software operations |
| Memory specs | 16 GB RAM, 500 GB disk | Hardware requirements |

Extracted entities refine search queries on iteration 2+ and determine evidence sufficiency.

### 5.4 Embedding & Indexing

Each chunk is embedded with `all-MiniLM-L6-v2` (384 dimensions) and stored in:

- **FAISS IndexFlatIP:** Cosine similarity search for semantically similar content
- **BM25:** Tokenized keyword index for exact term matching

Both indexes persist to `index_store/` and load on startup in ~1-2 seconds.

---

## 6. Modeling & AI Strategy

### 6.1 Two-Stage Retrieval

**Stage 1 — Broad Recall:** FAISS and BM25 each return top-15 candidates. RRF merges them into one ranked list. Casts a wide net.

**Stage 2 — Precision Re-ranking:** BGE cross-encoder scores each (query, chunk) pair jointly — much more accurate than separate encoding. Keeps only the top 5 chunks, dramatically reducing noise.

### 6.2 Agentic Multi-Step Reasoning

| Step | What Happens | LLM Call? |
|------|-------------|-----------|
| Enhance + Decompose | Fix typos, expand acronyms, split into sub-questions | Yes (1 call) |
| Tool Selection [4 points] | Classify query → keyword / semantic / hybrid | No (rule-based) |
| Iterative Retrieval | Search → extract entities → check sufficiency → refine if needed | No |
| Conflict Detection | Check for cross-document contradictions | Conditional (1 call) |
| Synthesis | Few-shot prompt with golden example + HITL examples | Yes (1 call) |
| Verification | Cross-check claims against source chunks | Conditional (1 call) |
| Verify-Fail Retry | Refine → re-retrieve → re-synthesize → re-verify | Conditional (2 calls) |

**Typical: 3 LLM calls in ~10-15 seconds.**

### 6.3 Key Design Decisions

| Decision | Chosen | Rejected | Why |
|----------|--------|----------|-----|
| Tool selection | Rule-based regex | LLM-based (4 calls) | Same accuracy, 0ms vs 12-20s |
| Analysis | Regex entities + keyword overlap | LLM per sub-Q (6+ calls) | Deterministic, 0 cost |
| Rank fusion | RRF (k=60) | Learned weights | No training data needed |
| Chunk size | 800 tokens | 512 fixed | EDA-driven, captures full procedures |
| Feedback | JSON + cosine similarity | Vector DB | Zero infrastructure |

### 6.4 Prompt Engineering

The synthesis prompt uses few-shot engineering with a golden example demonstrating:

- Leading with "Insufficient evidence" when docs don't cover the question
- Separating contradictory instructions by model instead of merging
- Grouping citations at end of paragraphs (not every sentence)
- Exact format: `[Source: DocumentName, Section: SectionName, Page: PageNumber]`

---

## 7. Evaluation Metrics & Results

### 7.1 Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Keyword Hit Rate** | % expected keywords in retrieved chunks | ≥70% |
| **Confidence Score** | LLM self-assessed confidence (0-1) | ≥70% |
| **Citation Completeness** | % citations with document + section | ≥80% |
| **Verification Pass Rate** | % answers passing self-verification | ≥70% |
| **Response Time** | End-to-end seconds per query | ≤30s |
| **Fallback Rate** | % returning "Insufficient Evidence" | Context-dependent |

### 7.2 Test Suite

10 official test questions across 3 categories (configuration, hardware, software):

| # | Question | Category |
|---|----------|----------|
| Q1 | What property do I set if I want the printers to enable after a restart? | Configuration |
| Q2 | How much RAM does the primary server need for document-level processing? | Hardware |
| Q3 | How much hard drive space should I allocate for DB2 logs? | Configuration |
| Q4 | Does RPD work with FusionPro? | Software |
| Q5 | What operating system does RPD run on? | Software |
| Q6 | How do I create a workflow? | Configuration |
| Q7 | What programs does RPD integrate with? | Software |
| Q8 | What is the command to shut down RPD? | Software |
| Q9 | How do I use locations? | Configuration |
| Q10 | What inserters does RPD support? | Hardware |

### 7.3 Running Evaluation

```bash
python -m evaluation.eval_harness        # Run 10 test cases → eval_results.json + eval_report.md
python -m evaluation.generate_dashboard  # Generate dashboard.html (Chart.js)
python -m evaluation.eda_analysis        # Run dataset EDA → eda_report.md
```

### 7.4 Evaluation Limitations (Transparency)

1. **Keyword hit rate is a proxy** — high overlap ≠ correct answer. Human review is the gold standard.
2. **Confidence is self-reported** — LLM rates itself; may not correlate with actual accuracy.
3. **Citation completeness ≠ correctness** — we verify format, not whether citations point to the right passage.
4. **No ground truth answers** — test cases define expected keywords, not exact answers.

---

## 8. Business Impact & Actionability

### 8.1 Stakeholders

| Stakeholder | Usage | Value |
|-------------|-------|-------|
| Tier-1 Support Agents | Ask during customer calls | Faster resolution, fewer escalations |
| Field Technicians | Look up procedures before servicing | Correct procedure for correct model |
| Customers (self-service) | Ask via chat interface | Reduced support ticket volume |
| Support Managers | Review dashboard metrics | Monitor quality, identify doc gaps |

### 8.2 Actionable API Response

Every response includes business-level fields:

```json
{
  "answer": "...(grounded answer with citations)...",
  "confidence": 0.82,
  "priority": "high",
  "escalation_needed": false,
  "escalation_reason": "",
  "action_summary": "RESOLVED: Follow the 3 step(s) above.",
  "sources": [...],
  "reasoning_steps": [...]
}
```

| Field | Logic | Business Use |
|-------|-------|--------------|
| `priority` | Critical if SC codes/safety keywords; high if hardware; normal otherwise | Ticket prioritization |
| `escalation_needed` | True if confidence < 40% or hard fallback | Auto-route to Tier-2/3 |
| `action_summary` | "RESOLVED: N steps" or "ESCALATE: reason" | Dashboard-friendly status |
| `sources` | Deduplicated document/section/page list | Audit trail |

### 8.3 HITL Feedback Loop

1. User asks → system answers
2. User clicks thumbs up → saved to `feedback_cache.json`
3. Future similar query → upvoted answer injected as few-shot example
4. System improves over time with zero retraining

---

## 9. How to Run the Project

### Prerequisites
- Python 3.10+
- API key for Gemini (free tier) or OpenAI

### Quick Start

```bash
# 1. Unzip and enter
unzip ricoh-agentic-rag.zip && cd ricoh-agentic-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Better retrieval quality
pip install FlagEmbedding

# 4. Configure LLM provider
cp .env.example .env
# Edit .env → set GEMINI_API_KEY=your-key (or OPENAI_API_KEY)

# 5. Add Ricoh docs (.pdf, .html, .docx) to data/

# 6. Build search index (one-time)
python build_index.py

# 7. Start server
python run.py

# 8. Open http://localhost:8000
```

### CLI Mode

```bash
python cli.py "How do I clear SC-542 error on IM C3000?"
```

### Performance Tuning (.env)

```env
# Fast (demo):     MAX_ITERATIONS=1  ENABLE_RERANKER=false  TIME_BUDGET_SECONDS=15
# Balanced:        MAX_ITERATIONS=2  ENABLE_RERANKER=true   TIME_BUDGET_SECONDS=30
# Quality-first:   MAX_ITERATIONS=2  ENABLE_RERANKER=true   TIME_BUDGET_SECONDS=45
```

---

## 10. Compliance Statement

### Ethical AI

- **Grounded only:** Never generates information not found in source documents
- **Transparent uncertainty:** Explicitly says "Insufficient Evidence" instead of guessing
- **Contradiction transparency:** Presents conflicting instructions separately, never merges them silently
- **Auditable:** Full reasoning trace (17+ steps) in every response
- **No personal data:** Processes only technical documentation; feedback stores query-answer pairs, not personal info
- **Human-in-the-loop:** Thumbs up/down keeps humans in control of answer quality
- **Safety-first:** Distinguishes software vs hardware procedures; warns when docs don't cover physical actions

### Data Usage
- All data from official Ricoh documentation in `data/`
- No external sources queried at runtime
- LLM API calls send chunks to Gemini/OpenAI — use Ollama for fully offline
- Feedback cache stored locally, never transmitted

### Licensing
- Built for hackathon/educational purposes
- All third-party libraries: open source (MIT, Apache 2.0, BSD)
- Ricoh documentation: proprietary (processed, not redistributed)
