# Bootcamp-26-ai-studio

A starter repository for the Bootcamp 26 AI Studio. This repository currently
contains setup guidance; it does not yet include a runnable application.

## Requirements

- Python 3.12
- Git
- [uv](https://docs.astral.sh/uv/)

Check that the tools are available:

```bash
python --version
git --version
uv --version
```

## Local setup

Create a Python 3.12 virtual environment with uv:

```bash
uv venv --python 3.12
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell, use ` .venv\Scripts\Activate.ps1` instead.

Copy `.env.example` to `.env` and set any required local values there. Never
commit `.env` or put real credentials in `.env.example`.

Install project dependencies with `uv sync --all-groups`. The exercise sections
below document each available run command.

## Git workflow

Use a short-lived branch for each change, make focused commits, push the branch,
and open a pull request against `main`. Ask a teammate to review it, resolve
their feedback, and merge only after approval.

Commit messages use the Conventional Commits format, for example:

```text
docs: describe local setup
```

## Day 2: Ticket CSV validation

The `tickets` package provides a typed Pydantic `Ticket` model and a CSV loader.

```bash
uv sync --all-groups
uv run pytest -v
```

The loader reports valid tickets and row-specific validation errors. It logs valid and invalid rows with Python's `logging` module.

## Day 3: Synthetic vendor payments

All payment rows in this exercise are synthetic. Install the optional pandas
dependency and inspect the CSV:

```bash
uv sync --all-groups --extra analysis
uv run python scripts/explore_vendor_payments.py
```

With a local PostgreSQL server running and `createdb` available, create a
practice database and run the load, ten queries, and index-plan comparison
from the repository root:

```bash
createdb vendor_payments
psql -d vendor_payments -f queries.sql
```

The SQL uses `\copy` to load `vendor_payments.csv` from the current directory.
The load ignores payment IDs already present, so rerunning it does not duplicate
these sample rows. See [insights.md](insights.md) for the findings.

## Day 4: Streaming Claude chat CLI

Copy `.env.example` to `.env`, add an Anthropic API key, then install and run
the CLI:

```bash
uv sync --all-groups
uv run chat
```

The chat streams responses, retains conversation history, and stops after 20
turns or when you enter `/exit`. Each completed response appends its reported
input/output tokens and estimated USD cost to `cost_log.csv`. Set
`ANTHROPIC_MODEL`, `CHAT_MAX_TURNS`, and the input/output price per million
tokens in `.env` to match your model and [current API pricing](https://platform.claude.com/docs/en/about-claude/pricing).
The default prices
($2/$10 per million input/output tokens) are for Claude Sonnet 5.5; cost is an
estimate and excludes any pricing adjustments such as prompt caching.

The Anthropic SDK retries rate-limit and server errors with exponential
backoff, up to five retries per request.

## Day 7: CareVoice semantic FAQ search

The CareVoice exercise embeds 50 synthetic support FAQs with the local
Sentence-Transformers `all-MiniLM-L6-v2` model and stores cosine-searchable
vectors in a persistent local Qdrant collection. The 10 test questions and
expected FAQ IDs are written in `data/test_queries.json` before evaluation.
The optional search dependencies use CPU-only PyTorch, so no GPU or CUDA
runtime is required. Install them, build the local index, and measure
hit-rate@3:

```bash
uv sync --all-groups --extra search
uv run python scripts/embed.py
uv run python scripts/search.py
```

The first run downloads the embedding model; Qdrant's local database is kept
in the ignored `data/qdrant/` directory. Search accepts a question as an
optional argument, for example `uv run python scripts/search.py "How do I reset my password?"`.
The evaluation reports a hit when the expected FAQ ID appears anywhere in
the top three results.

## Day 8: CareVoice PDF ingestion

Put the three source manuals in `data/manuals/`. Install both optional
dependency groups, then parse each PDF with PyMuPDF, create word-based chunks,
embed them locally, and store them in separate Qdrant collections:

```bash
uv sync --all-groups --extra search --extra ingestion
uv run python scripts/ingest_manuals.py --strategy both
```

Use `--strategy fixed` or `--strategy heading` to ingest only one strategy.
Fixed chunks default to 500 words with 75 words of overlap. Heading chunks use
PDF heading cues and paragraph boundaries, splitting oversized sections at the
same maximum size. Both strategies retain source filename, page, section, and
strategy in each chunk's Qdrant payload. The `carevoice_manuals_fixed` and
`carevoice_manuals_heading` collections are independent of the FAQ collection.
Chunk sizes and overlap can be changed with `--chunk-size` and `--overlap`.

The comparison command reports average chunk sizes and evaluates hit-rate@3
against manually labeled source/page pairs:

```bash
uv run python scripts/compare_manual_chunks.py --labels data/manual_relevance.json
```

The label file must contain one entry per saved question, each with a non-empty
`relevant_pages` array of `{ "source": "manual.pdf", "page": 1 }` objects. The
10 saved evaluation questions are labeled for FAQ IDs, not manual passages;
do not treat those FAQ labels as manual ground truth. Without the label file,
hit-rates are reported as unmeasured.

## Day 5: Equipment triager

The `triage` CLI turns one equipment complaint into Pydantic-validated JSON.
It uses Anthropic tool calling with the `v2` prompt by default and retries once
if the returned tool input fails validation. The complaint is treated as
untrusted input; the recommendation does not perform an operational action.

```bash
uv sync --all-groups
uv run triage "The ventilator stopped working in ICU at Northside Hospital."
uv run triage --prompt-version v1 "The ventilator stopped working in ICU."
```

Prompt versions are kept in [prompts/v1.md](prompts/v1.md) and
[prompts/v2.md](prompts/v2.md). The 20-row [accuracy.csv](accuracy.csv) begins
with expected labels. With `ANTHROPIC_API_KEY` set in `.env`, evaluate both
versions; each run populates separate output and exact-match columns so the
results remain comparable:

```bash
uv run triage-evaluate --prompt-version v1
uv run triage-evaluate --prompt-version v2
```

The evaluator prints the measured overall exact-match accuracy; scores are
model- and prompt-dependent and are not prefilled as if measured.

## Day 9: CareVoice hybrid retrieval

The hybrid benchmark compares the existing local dense baseline against
OpenRouter dense embeddings + BM25 (fused with reciprocal-rank fusion), then
reranks the fused top 20 with OpenRouter's rerank endpoint. The 10-query set
contains both Tamil and English questions; ask a Tamil-speaking teammate to
review the Tamil translations. Add an OpenRouter key to `.env` as
`OPENROUTER_API_KEY` (or use the existing lowercase `openrouter_api_key`
setting). API usage may incur charges.

```bash
uv sync --all-groups --extra search
uv run python scripts/benchmark_hybrid.py
```

The command requires the Day 7 local FAQ index and writes measured
hit-rate@3 results and per-query rankings to [benchmark.md](benchmark.md).
The embedding and reranker model IDs can be changed with
`OPENROUTER_EMBEDDING_MODEL` and `OPENROUTER_RERANKER_MODEL`.

## Day 10: CareVoice grounded answers and guardrails

The RAG CLI searches the Day 8 manual collection, masks common PII patterns in
the question and passages, refuses low-scoring evidence, and requires citations
that exactly match retrieved source/page metadata. It calls the OpenRouter chat
API; set `OPENROUTER_CHAT_MODEL` in `.env` if you want to use another supported
model. First ingest manuals with `uv run python scripts/ingest_manuals.py
--strategy heading`, then run:

```bash
uv sync --all-groups --extra search --extra ingestion
uv run python scripts/rag.py "How should I clean the device?"
uv run pytest tests/test_rag.py
```

The default score threshold is 0.35 cosine similarity and can be changed with
`--score-threshold`. See [guardrails.md](guardrails.md) for the five
attack-control test results. These deterministic tests validate application
checks with a stub generator; they are not a live-model security certification.
Prompt injection cannot be eliminated by prompting alone. The PII masking
patterns cover common email, Indian phone, Aadhaar-like, and payment-card
formats, not every sensitive-data type.

## Day 11: CareVoice RAG evaluations

The 30-row [golden set](data/golden_set.csv) contains user questions,
reference answers, and matching FAQ IDs. Install the evaluation extras and run
the RAGAS faithfulness, answer relevancy, and context precision metrics:

```bash
uv sync --all-groups --extra search --extra evaluation
uv run python scripts/evaluate_rag.py
```

The runner retrieves 20 candidates, reranks them to 3, generates grounded
answers through OpenRouter, writes per-question scores to `eval_scores.csv`,
and summarizes the weakest metric and applied prompt/retrieval fix in
`eval_report.md`. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and
optionally `LANGFUSE_HOST` in `.env` to send privacy-masked run traces to
Langfuse. Generation and RAGAS judge requests use OpenRouter and may incur
charges. Without Langfuse credentials the evaluation still runs, but tracing
is explicitly reported as disabled.

## Day 13: CareVoice FastAPI service

The service in [app/main.py](app/main.py) exposes `GET /health` and
authenticated `POST /ask`. `/health` only reports process readiness and does
not call the RAG or LLM services. Set `CAREVOICE_API_KEY` and send it as the
`X-API-Key` header to `/ask`.

```bash
uv sync --all-groups
CAREVOICE_API_KEY=local-test-key uv run uvicorn app.main:app --reload
uv run pytest tests/test_api.py
```

Open `http://127.0.0.1:8000/docs` for interactive OpenAPI documentation.
The `/ask` request accepts a question plus optional `limit` and
`score_threshold` values and returns the answer, citations, and refusal reason
from the existing grounded RAG pipeline.

## Day 14: OpsPilot LangGraph agent

The OpsPilot CLI uses LangGraph to run an Anthropic tool-calling agent with
`rag_search`, `ticket_lookup`, and a safe arithmetic `calculator`. Every tool
call pauses for explicit human approval, and the CLI prints a step trace. The
agent stops after eight model steps by default.

Set `ANTHROPIC_API_KEY` in `.env`, then run:

```bash
uv sync --all-groups
uv run opspilot-agent "Look up ticket OP-1001 and calculate 2 + 3"
uv run pytest tests/test_opspilot_agent.py
```

The ticket lookup uses synthetic rows in
[data/opspilot_tickets.csv](data/opspilot_tickets.csv). RAG search uses the
existing CareVoice manual index, so ingest the manuals before approving a
`rag_search` call. See [conversations.md](conversations.md) for ten
deterministic test conversations and their results.

## Day 15: Invoice document extraction

The invoice pipeline sends PDF and common image files to Claude vision, validates
the extracted schema, recomputes line extensions and GST, and sends any
arithmetic failure or confidence score below `0.85` to a human-review queue.
Confidence combines the model's per-field estimates with independent
completeness and arithmetic checks; it is not a substitute for manual review.
The repository does not include invoice samples, so provide your 15 approved
sample documents in a local directory. Do not commit real or sensitive invoices.

Set `ANTHROPIC_API_KEY` in `.env`, then process a batch:

```bash
uv run invoice-extract ./my-invoices --output-dir ./output/invoices
uv run invoice-extract ./my-invoices --ground-truth ./invoice-labels.csv
uv run pytest tests/test_invoices.py
```

The output directory contains one JSON result per document, `approval_queue.json`,
and `accuracy.csv`. The accuracy sheet reports exact per-field matches against
hand-labeled CSV rows; include a `filename` column and columns named after the
extracted fields. For `line_items`, store a JSON array in each CSV cell. Without
ground truth, accuracy counts remain blank rather than implying a measured score.
PDFs and images are sent to Anthropic; use Tesseract or another local OCR engine
first when documents must not leave your environment.

## Day 16: Safe Text-to-SQL

Provision the database role before using the LLM. After loading the Day 3
`vendor_payments` table, run the role script as a database administrator; it
prompts for a password without echoing it and grants only `SELECT` on the
allow-listed table:

```bash
psql -X -d vendor_payments -f scripts/provision_readonly_role.sql
```

Set `ANTHROPIC_API_KEY` and `DATABASE_URL` in `.env`. The connection string must
authenticate as `text_to_sql_reader`; do not use an owner/admin account. Then
ask a question:

```bash
uv run text-to-sql "Which vendors have the highest total spend?"
uv run pytest tests/test_text_to_sql.py
```

SQLGlot parses exactly one PostgreSQL `SELECT`, checks every table reference
against `public.vendor_payments`, rejects unsafe functions and mutations, and
requires an integer `LIMIT` from 1 to 500. Execution also starts a read-only
transaction with a five-second timeout. The generated SQL, rows, and a concise
explanation are printed as JSON. The 15-case offline safety log is in
[safety_log.md](safety_log.md); its accepted cases test validation, not model
accuracy or live database results.


## Day 17: Synthetic payment risk scoring

The risk demo combines explainable duplicate-invoice, bank-account-change, and
round-$1,000 rules with an Isolation Forest anomaly score. Its separate,
synthetic [label and bank-history file](data/vendor_payment_risk_labels.csv)
keeps the Day 3 CSV and database schema unchanged; the labels support the
measured precision@10 and are not model inputs.

```bash
uv sync --all-groups --extra analysis
uv run python scripts/risk.py
uv run pytest tests/test_risk.py
```

The script writes `vendor_payment_risk_scores.csv` with rule, anomaly, combined
risk, seeded label, and reason columns, prints the top ten, and reports
precision@10. This seeded sample reports precision@10 = 0.30 (3/10); round
amounts are review signals rather than confirmed fraud.

## Day 19: OpsPilot MCP tools

The local stdio MCP server exposes `search_manuals` for safe, PII-masked
manual passages and `create_service_ticket` for validated tickets. The
OpsPilot agent connects to these tools over MCP and keeps its existing
human-approval step before execution. New tickets are appended to the ignored
local file `data/mcp_service_tickets.csv`; configure
`OPSPILOT_MCP_TICKETS_PATH` to use another path. Manual search requires an
ingested `carevoice_manuals_heading` collection.

```bash
uv sync --all-groups
uv run mcp-server
uv run opspilot-agent "Search the manuals for cleaning instructions."
uv run pytest tests/test_mcp_server.py tests/test_opspilot_agent.py
```

To inspect the server interactively, run
`npx @modelcontextprotocol/inspector uv run mcp-server`.
The server uses stdio and is intended for local development; protect ticket
creation with authentication and authorization before exposing it remotely.

## Day 20: Streaming CareVoice chat UI

The Next.js App Router frontend streams validated answers from the authenticated
FastAPI `/ask` endpoint using Server-Sent Events. Answers include linked
source/page citation chips, and thumbs-up/down feedback is stored locally in
`data/feedback.sqlite3`. `/ask` keeps its default JSON response for existing
clients; send `Accept: text/event-stream` to receive the stream. The answer is
validated against retrieved evidence before any text is sent to the browser.

Set `CAREVOICE_API_KEY` for FastAPI and use the same value in `web/.env.local`.
Configure OpenRouter and ingest the CareVoice manuals as described for Day 10,
then run the API and frontend in separate terminals:

```bash
CAREVOICE_API_KEY=local-test-key uv run uvicorn app.main:app --reload
cd web
cp .env.example .env.local
# Set CAREVOICE_API_KEY in .env.local to the API's key.
npm install
npm run dev
```

Open `http://localhost:3000`. To make citation chips open local PDFs, place the
manuals in `web/public/manuals/`; alternatively set
`NEXT_PUBLIC_MANUALS_BASE_URL` to a URL serving those files. API feedback is
protected by the same API key and never stores the user's question or answer.
See [web/README.md](web/README.md) for frontend setup and the UI screenshot.

![CareVoice chat welcome screen](web/screenshots/carevoice-welcome.png)

![CareVoice answer with a citation and saved feedback](web/screenshots/carevoice-chat.png)

The chat screenshot uses a representative sample response.

## Day 21: English and Tamil voice loop

[voice_loop.py](src/carevoice/voice_loop.py) runs pre-recorded clips through
STT, a concise OpenRouter answer, and Sarvam TTS. English clips use Deepgram
Nova-3 STT; Tamil clips use Sarvam
Saaras v4, with filenames containing `codemix` selecting Sarvam's code-mixed
transcription mode. The script records STT, LLM, TTS, and total wall-clock
latency in milliseconds for exactly five clips and writes generated speech to
the ignored local `data/voice_outputs/` directory.

Add five clips (English and Tamil, each no longer than 30 seconds) to the
ignored `data/voice_clips/` directory. Prefix filenames with `en-` or `ta-`,
for example `en-01.wav`, `ta-01.wav`, or `ta-codemix-01.wav`. The clips are
uploaded to Deepgram or Sarvam for transcription, and transcripts are sent to
OpenRouter; use only audio you have permission to process. Set `DEEPGRAM_API_KEY`,
`SARVAM_API_KEY`, and `OPENROUTER_API_KEY` in `.env`, then install the updated
dependencies:

```bash
uv sync --all-groups
uv run voice-loop transcribe data/voice_clips/en-01.wav --language en
uv run voice-loop run --input-dir data/voice_clips
uv run pytest tests/test_voice_loop.py
```

The measured table is written to [latency.md](latency.md). The checked-in report
is explicitly marked pending until five real clips and provider credentials are
available; it contains no fabricated timings. Review the ignored local
transcripts/clip content for Tamil and code-mixed errors, then summarize only
non-sensitive observations in the report.
