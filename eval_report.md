# CareVoice Day 11 evaluation report

## Dataset

`data/golden_set.csv` contains 30 distinct question/reference/source rows,
validated against the matching FAQ entries. The content is synthetic FAQ data.

## RAGAS results

| Metric | Score |
| --- | ---: |
| Faithfulness | Not measured |
| Answer relevancy | Not measured |
| Context precision | Not measured |

The evaluation runner was attempted, but OpenRouter returned `402 Payment
Required` during answer generation. A zero-cost model check then returned
`429 Too Many Requests`. No complete RAGAS run was produced, so there is no
valid weakest metric to report. Scores are intentionally left blank rather
than estimated.

## Fix and next step

The evaluation pipeline now reranks 20 dense candidates to the best 3 before
answer generation, and the answer prompt limits responses to three concise,
evidence-grounded sentences. This is a retrieval/grounding improvement, not a
measured RAGAS fix; rerun the metrics after OpenRouter usage is available to
identify and address the actual weakest score.

## Tracing

Langfuse tracing is implemented in the runner, but no traces were sent because
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are not configured in `.env`.
Add those keys (and `LANGFUSE_HOST` if using a self-hosted instance) to view
traces, then rerun the evaluation.

## Reproduce

```bash
uv sync --all-groups --extra search --extra evaluation
uv run python scripts/evaluate_rag.py
```

The runner writes numeric results to `eval_scores.csv` and replaces this
report with measured metric means and the weakest-metric fix after a successful
run.
