# Problem Understanding & Business Framing

## 1. The Problem

Ricoh's field service technicians and enterprise customers rely on hundreds of pages of technical documentation — hardware manuals, software configuration guides, error code references, and integration specifications — spread across multiple PDFs, HTML pages, and DOCX files.

Today, when a technician encounters a printer error code (e.g., SC-542) or a customer needs to configure Ricoh ProcessDirector for their production print environment, the troubleshooting workflow looks like this:

1. **Manual search** across 3-5 different documents
2. **Cross-reference** hardware symptoms with software configuration guides
3. **Mentally combine** scattered information into a coherent diagnostic sequence
4. **Hope** that no step was missed

This process takes 15-45 minutes per issue. For a service organization handling thousands of tickets monthly, that translates directly to:
- Longer mean time to resolution (MTTR)
- Higher cost per service call
- Frustrated customers waiting for answers
- Risk of misdiagnosis when steps are missed

## 2. The Users

| User | Context | Pain Point |
|------|---------|------------|
| **Field Service Technician** | On-site at a customer location, time-pressured, needs exact steps | Cannot search across multiple manuals simultaneously; misses cross-references between hardware and software docs |
| **Remote Support Agent** | Handling phone/chat support tickets | Needs to synthesize answers quickly while the customer waits; cannot verify if their answer covers all edge cases |
| **Enterprise Customer (IT Admin)** | Configuring Ricoh ProcessDirector in-house | Documentation is comprehensive but dense; simple questions like "what OS does RPD run on?" require digging through 200+ page manuals |

## 3. Why This Matters (Business Impact)

**Quantifiable impact of reducing troubleshooting time by 60%:**

- If a technician handles 8 tickets/day and spends 30 min searching docs per ticket → 4 hours/day on search
- A 60% reduction → 2.4 hours saved/day → reclaimed for additional service calls
- Across a 500-technician workforce: **1,200 hours/day** recaptured
- At $50/hour loaded cost: **$60,000/day** or **$15.6M/year** in efficiency gains

Beyond cost: every minute a production printer is down costs the *customer* money. Faster resolution directly protects Ricoh's customer retention and Net Promoter Score.

## 4. What Success Looks Like

| Metric | Target | Why |
|--------|--------|-----|
| **Answer Accuracy** | >85% of answers verified correct against source docs | The system is only useful if technicians can trust it |
| **Citation Rate** | 100% of factual claims include source citation | Traceability is non-negotiable for technical support |
| **Retrieval Recall** | >80% of relevant passages found across multi-doc queries | Missing a critical step in a procedure is worse than no answer |
| **Hallucination Rate** | <5% (measured by verification step) | A fabricated troubleshooting step could damage equipment |
| **Response Time** | <30 seconds end-to-end | Must be faster than manual search to justify adoption |
| **Fallback Rate** | "Insufficient Evidence" triggered <20% of the time | Too many fallbacks means the system is useless in practice |

## 5. Key Assumptions

1. **The provided dataset is representative.** We assume the Google Drive document subset covers sufficient breadth of Ricoh ProcessDirector and hardware documentation to answer the 10 test questions. In production, this would expand to Ricoh's full documentation corpus.

2. **Technicians ask natural-language questions.** We assume users will type queries like "How do I create a workflow?" rather than keyword strings like "workflow creation steps RPD." The query enhancement step handles both, but is optimized for natural language.

3. **Accuracy > Speed.** For technical troubleshooting, a correct answer in 25 seconds is infinitely better than a fast but wrong answer in 3 seconds. This is why we invest in verification (Step 6) even though it adds latency.

4. **Multi-step reasoning is required, not optional.** Simple RAG (retrieve → generate) fails on questions like "How much RAM does the primary server need if I will be doing document-level processing?" because the answer depends on combining information from system requirements AND processing configuration sections. The agentic loop is architecturally necessary, not a feature add.

5. **Zero hallucination is the target, not a marketing claim.** The hard fallback ("Insufficient Evidence") exists because we acknowledge no system is 100% accurate. Stating uncertainty is safer than guessing for equipment that costs $50,000-$500,000.

## 6. Scope Boundaries

**In scope:**
- Text-based technical Q&A from provided documentation
- Multi-document evidence synthesis
- Citation-backed answers with confidence scoring
- Iterative retrieval with self-correction

**Out of scope (for this PoC):**
- Image/diagram interpretation from manuals (multimodal)
- Real-time integration with Ricoh's ticketing system
- User authentication / role-based access
- Multi-language support
- Voice-based interaction

## 7. Differentiation from Simple RAG

| Capability | Simple RAG | Our Agentic System |
|-----------|------------|---------------------|
| Query handling | Single search pass | Query decomposition into sub-questions |
| Retrieval | One vector search | Hybrid (FAISS + BM25) with RRF fusion |
| Iteration | None | Up to 3 retrieval passes with query refinement |
| Tool selection | Fixed pipeline | LLM-driven dynamic tool choice |
| Verification | None | Draft cross-checked against source chunks |
| Failure handling | Generates anyway | Hard fallback with "Insufficient Evidence" |
| Observability | Black box | Full reasoning trace visible to user |
