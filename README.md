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