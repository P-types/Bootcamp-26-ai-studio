# Day 8 · Manual chunking comparison

The intended comparison uses the same 10 questions in
[`data/test_queries.json`](data/test_queries.json), with hit-rate@3 and average
chunk size measured for both strategies.

| Strategy | Hit-rate@3 | Average chunk size |
|---|---:|---:|
| Fixed (500 words, 75-word overlap) | Not measured | Not measured |
| Heading + paragraph (500-word maximum) | Not measured | Not measured |

**Why measurements are pending:** no manual PDFs are included in this
repository, and the 10 saved questions are labeled with expected FAQ IDs rather
than relevant manual passages. Reporting a manual hit-rate without source
documents and manual-specific relevance labels would be misleading. The
average chunk size also depends on the actual PDFs.

To collect the chunk counts and average sizes, add the three PDFs to
`data/manuals/` and run:

```bash
uv run python scripts/ingest_manuals.py --strategy both
```

Then create a label file containing one record per question, with relevant
manual source/page pairs, and run:

```bash
uv run python scripts/compare_manual_chunks.py --labels data/manual_relevance.json
```

Keep the question set and page-level annotation rule identical across both
strategies for a fair comparison.
