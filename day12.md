# Day 12 - RAG Week Quiz, Blog Draft, and Retro

## Quiz 2

Score: **10/10 (repository self-check)**

This is a knowledge consolidation quiz for Days 7-11, not an external
certification.

| # | Question | Answer |
| --- | --- | --- |
| 1 | What does an embedding represent? | A dense vector that locates semantically similar text near other text in vector space. |
| 2 | Why use lexical search alongside dense retrieval? | BM25 can match exact terms, names, numbers, and phrases that dense embeddings may miss. |
| 3 | What is reciprocal-rank fusion? | It combines ranked document lists by giving a document a score based on its rank in each list. |
| 4 | What evidence metadata should a RAG answer cite? | The same source and page values returned with the retrieved passages. |
| 5 | When should a RAG system refuse to answer? | When retrieval evidence is absent or below the configured relevance threshold. |
| 6 | What is reranking? | Reordering a retrieved candidate set with a model that directly scores query-passage relevance. |
| 7 | What does faithfulness measure? | Whether a generated answer is supported by the retrieved context. |
| 8 | What does answer relevancy measure? | Whether the answer addresses the user's question rather than giving unrelated supported material. |
| 9 | What does context precision measure? | Whether relevant retrieved context is ranked above irrelevant retrieved context. |
| 10 | Why is guardrail testing not a complete security certification? | It exercises known controls and cannot prove resistance against unknown attacks or live-model behavior. |

## Blog #2 draft: Building a grounded RAG pipeline

### Opening

Retrieval-augmented generation only becomes useful when retrieval, prompting,
and code-level controls operate as one pipeline. We built a CareVoice example
from local FAQ embeddings through hybrid retrieval, reranking, grounded
generation, guardrails, and evaluation.

### Embeddings and semantic FAQ search

Each FAQ was converted into a vector with `all-MiniLM-L6-v2` and stored in
Qdrant. Semantic search found conceptually related FAQs, while the repository's
ten-query evaluation made hit-rate@3 measurable.

### Hybrid retrieval and reranking

On the Day 9 benchmark, dense MiniLM retrieval reached 40% hit-rate@3. Hybrid
dense plus BM25 retrieval reached 50%, and adding reranking reached 90%. This
shows the value of combining lexical and semantic candidates before spending
reranking capacity on the final set.

### Grounded answers and guardrails

The Day 10 pipeline searches manuals, removes common PII patterns, refuses
low-scoring evidence, and validates citations against retrieved source/page
metadata. Deterministic tests blocked direct overrides, extraction requests,
indirect injection, fabricated citations, and off-topic questions. These checks
are application safeguards, not proof that a live model is fully safe.

### Evaluation and observability

Day 11 added a 30-row golden set and a RAGAS runner for faithfulness, answer
relevancy, and context precision. A complete run was blocked by
OpenRouter `402 Payment Required` and a later `429 Too Many Requests`. Langfuse
tracing was also prepared but remained disabled without credentials.

### Key lesson

The pipeline is stronger because each stage has a measurable or testable
contract. Retrieval quality, grounded output, source validity, and refusal
behavior are different concerns, so each needs its own checks.

### Next steps

1. Rerun RAGAS with working OpenRouter credits and credentials.
2. Add manual PDFs and manual-specific relevance labels for a fair chunk comparison.
3. Configure Langfuse and inspect privacy-masked traces.
4. Build a production-style refusal and citation test suite.

## Week 2 retro

### Did

- Built semantic, hybrid, reranked, grounded, guardrail, and RAGAS pipeline stages.
- Measured hybrid retrieval: 40% baseline, 50% hybrid, 90% hybrid plus rerank.
- Added a 30-row golden set, prompt tracing hooks, guardrail tests, and this recap.

### Learned

Reranking is the weakest concept to recall from memory. Repeated exposure helps:
rerank a small candidate set by directly scoring each query-passage pair instead
of treating dense and lexical scores as the final answer.

### Blockers

- Day 11 RAGAS metrics are not measured because OpenRouter lacks usage availability.
- Langfuse traces are not sent because public and secret keys are absent.
- Manual chunk metrics are pending because source PDFs and manual-page labels are absent.
- The external quiz score is not recorded; this repository self-check score is 10/10.

## 60-second RAG pipeline

An ingestion step converts source text into chunks and stores embeddings in
Qdrant. Retrieval combines dense semantic search and BM25 candidates, merges
them with reciprocal-rank fusion, and reranks the best candidates. The
generation step receives only relevant passages, redacts common PII, refuses
low-score evidence, and produces a concise answer with source/page citations.
Code validates every citation and replaces invalid output with a refusal.
RAGAS scores faithfulness, answer relevancy, and context precision, while
Langfuse traces provide observability. Finally, guardrail and golden-set tests
detect regressions.
