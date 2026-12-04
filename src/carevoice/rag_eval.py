from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

from carevoice.hybrid_search import OpenRouterClient, rerank_candidates
from carevoice.rag import DEFAULT_CHAT_MODEL, Evidence, answer_from_evidence, mask_pii
from carevoice.search import (
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
    FAQ,
    SearchResult,
    load_faqs,
    search_many,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_SET = ROOT / "data" / "golden_set.csv"
DEFAULT_SCORES_PATH = ROOT / "eval_scores.csv"
DEFAULT_REPORT_PATH = ROOT / "eval_report.md"
DEFAULT_EVAL_MODEL = "openai/gpt-4o-mini"


@dataclass(frozen=True)
class GoldenCase:
    question: str
    reference: str
    source_id: str


@dataclass(frozen=True)
class EvalCase:
    golden: GoldenCase
    response: str
    contexts: list[str]
    faithfulness: float
    answer_relevancy: float
    context_precision: float


class JudgeAPIError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"OpenRouter judge request returned HTTP {status_code}")
        self.status_code = status_code


def load_golden_set(path: str | Path = DEFAULT_GOLDEN_SET) -> list[GoldenCase]:
    with Path(path).open(encoding="utf-8", newline="") as golden_file:
        reader = csv.DictReader(golden_file)
        if reader.fieldnames != ["question", "reference", "source_id"]:
            raise ValueError("Golden set columns must be question,reference,source_id")
        cases = []
        for index, row in enumerate(reader, start=2):
            values = [row.get(name) for name in ("question", "reference", "source_id")]
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"Golden row {index} must have question, reference, and source_id")
            question, reference, source_id = (value.strip() for value in values)
            cases.append(GoldenCase(question, reference, source_id))
    if len(cases) != 30:
        raise ValueError(f"Golden set must contain exactly 30 complete rows; found {len(cases)}")
    if len({case.question for case in cases}) != len(cases):
        raise ValueError("Golden set questions must be unique")
    return cases


def validate_golden_set(cases: list[GoldenCase], faqs: list[FAQ]) -> None:
    faq_by_id = {faq.id: faq for faq in faqs}
    for case in cases:
        source = faq_by_id.get(case.source_id)
        if source is None or source.question != case.question or source.answer != case.reference:
            raise ValueError(f"Golden row does not match FAQ source {case.source_id!r}")


def _format_context(result: SearchResult) -> str:
    return f"FAQ ID: {result.id}\nQuestion: {result.question}\nAnswer: {result.answer}"


def _trace_client():
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key or "replace-me" in {public_key, secret_key}:
        print(
            "Langfuse tracing disabled: set LANGFUSE_PUBLIC_KEY and "
            "LANGFUSE_SECRET_KEY in .env to publish traces.",
            file=sys.stderr,
        )
        return None

    from langfuse import get_client

    return get_client()


def _traced_generation(langfuse, question: str, contexts: list[str]):
    if langfuse is None:
        return nullcontext(None)
    return langfuse.start_as_current_observation(
        as_type="span",
        name="carevoice-golden-set-rag",
        input={
            "question": mask_pii(question),
            "contexts": [mask_pii(context) for context in contexts],
        },
    )


async def _score_cases(
    records: list[tuple[GoldenCase, str, list[str]]],
    *,
    api_key: str,
    model: str,
    embedding_model: str,
) -> list[EvalCase]:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness

    evaluator_client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        timeout=60,
        max_retries=0,
    )
    llm = llm_factory(model, client=evaluator_client)
    embeddings = HuggingFaceEmbeddings(model=embedding_model, device="cpu")
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
    }

    semaphore = asyncio.Semaphore(3)

    async def score_one(
        golden: GoldenCase, response: str, contexts: list[str]
    ) -> EvalCase:
        async with semaphore:
            faithfulness = await asyncio.wait_for(
                metrics["faithfulness"].ascore(
                    user_input=golden.question,
                    response=response,
                    retrieved_contexts=contexts,
                ),
                timeout=75,
            )
            answer_relevancy = await asyncio.wait_for(
                metrics["answer_relevancy"].ascore(
                    user_input=golden.question,
                    response=response,
                ),
                timeout=75,
            )
            context_precision = await asyncio.wait_for(
                metrics["context_precision"].ascore(
                    user_input=golden.question,
                    reference=golden.reference,
                    retrieved_contexts=contexts,
                ),
                timeout=75,
            )
            metric_scores = [
                float(faithfulness.value),
                float(answer_relevancy.value),
                float(context_precision.value),
            ]
            if any(not math.isfinite(score) for score in metric_scores):
                raise ValueError("RAGAS returned a non-finite score")
            return EvalCase(
                golden=golden,
                response=response,
                contexts=contexts,
                faithfulness=metric_scores[0],
                answer_relevancy=metric_scores[1],
                context_precision=metric_scores[2],
            )

    try:
        scored = await asyncio.gather(
            *(score_one(golden, response, contexts) for golden, response, contexts in records)
        )
    finally:
        await evaluator_client.close()
    return list(scored)


def _write_scores(path: Path, cases: list[EvalCase]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "question",
                "source_id",
                "faithfulness",
                "answer_relevancy",
                "context_precision",
            ],
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "question": case.golden.question,
                    "source_id": case.golden.source_id,
                    "faithfulness": f"{case.faithfulness:.4f}",
                    "answer_relevancy": f"{case.answer_relevancy:.4f}",
                    "context_precision": f"{case.context_precision:.4f}",
                }
            )


def _write_report(path: Path, cases: list[EvalCase], *, traced: bool, model: str) -> str:
    metrics = {
        "Faithfulness": statistics.mean(case.faithfulness for case in cases),
        "Answer relevancy": statistics.mean(case.answer_relevancy for case in cases),
        "Context precision": statistics.mean(case.context_precision for case in cases),
    }
    weakest = min(metrics, key=metrics.get)
    fixes = {
        "Faithfulness": (
            "Applied: the answer prompt now limits output to three concise sentences "
            "grounded in evidence, with citations validated before returning."
        ),
        "Answer relevancy": (
            "Applied: the answer prompt now requires a direct answer in at most three "
            "concise sentences and excludes unrelated details."
        ),
        "Context precision": (
            "Applied: rerank the top 20 dense candidates and send only the best 3 "
            "contexts to answer generation."
        ),
    }
    lines = [
        "# CareVoice RAG evaluation report",
        "",
        f"Evaluated {len(cases)} golden questions using RAGAS and `{model}` as the judge.",
        "Golden references come from the matching synthetic CareVoice FAQ records.",
        "Answer-relevancy embeddings use the local Sentence-Transformers model.",
        "",
        "| Metric | Mean score (0-1) |",
        "| --- | ---: |",
        *[f"| {name} | {value:.3f} |" for name, value in metrics.items()],
        "",
        f"**Weakest metric:** {weakest} ({metrics[weakest]:.3f}).",
        "",
        f"**Fix applied:** {fixes[weakest]}",
        "",
        "Re-run the same golden set after future retrieval or prompt changes to "
        "measure whether the weakest metric improves.",
        "",
        f"Langfuse tracing: {'enabled' if traced else 'disabled (credentials not configured)'}.",
        "Scores are model- and judge-dependent and should be treated as a baseline, "
        "not a production quality guarantee.",
        "",
        "See `eval_scores.csv` for per-question metric scores.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return weakest


def run(
    *,
    golden_path: Path,
    qdrant_path: str,
    collection_name: str,
    embedding_model: str,
    chat_model: str,
    eval_model: str,
    top_k: int,
    candidate_k: int,
    scores_path: Path,
    report_path: Path,
) -> None:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("openrouter_api_key")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY in .env to run generation and RAGAS")
    if not 1 <= top_k <= candidate_k:
        raise ValueError("--top-k must be between 1 and --candidate-k")

    golden = load_golden_set(golden_path)
    faqs = load_faqs()
    validate_golden_set(golden, faqs)
    retrieval = search_many(
        [case.question for case in golden],
        qdrant_path=qdrant_path,
        model_name=embedding_model,
        collection_name=collection_name,
        limit=candidate_k,
    )

    langfuse = _trace_client()
    records: list[tuple[GoldenCase, str, list[str]]] = []
    with OpenRouterClient() as client:
        def generate_one(
            index: int, case: GoldenCase, candidates: list[SearchResult]
        ) -> tuple[GoldenCase, str, list[str]]:
            reranked = rerank_candidates(client, case.question, candidates, limit=top_k)
            contexts = [_format_context(item) for item in reranked]
            evidence = [
                Evidence(
                    source=item.id,
                    page=1,
                    text=f"Question: {item.question}\nAnswer: {item.answer}",
                    score=1.0,
                )
                for item in reranked
            ]
            with _traced_generation(langfuse, case.question, contexts) as span:
                answer = answer_from_evidence(
                    case.question,
                    evidence,
                    client,
                    model=chat_model,
                )
                if span is not None:
                    span.update(
                        output={
                            "answer": mask_pii(answer.answer),
                            "citations": answer.citations,
                            "refused": answer.refused,
                        }
                    )
            print(f"Generated {index}/{len(golden)} answers.", file=sys.stderr, flush=True)
            return case, answer.answer, contexts

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(generate_one, index, case, candidates)
                for index, (case, candidates) in enumerate(
                    zip(golden, retrieval, strict=True), start=1
                )
            ]
            future_indexes = {future: index for index, future in enumerate(futures)}
            generated: list[tuple[GoldenCase, str, list[str]] | None] = [None] * len(futures)
            for future in as_completed(futures):
                generated[future_indexes[future]] = future.result()
            records.extend(record for record in generated if record is not None)

    if langfuse is not None:
        langfuse.flush()
    try:
        from openai import APIStatusError

        scored = asyncio.run(
            _score_cases(
                records,
                api_key=api_key,
                model=eval_model,
                embedding_model=embedding_model,
            )
        )
    except APIStatusError as exc:
        raise JudgeAPIError(exc.status_code) from exc
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_scores(scores_path, scored)
    weakest = _write_report(report_path, scored, traced=langfuse is not None, model=eval_model)
    print(f"Evaluated {len(scored)} golden questions.")
    print(f"Weakest metric: {weakest}.")
    print(f"Wrote {scores_path} and {report_path}.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run RAGAS on the CareVoice 30-question golden set."
    )
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument("--db", default=str(DEFAULT_QDRANT_PATH))
    parser.add_argument("--collection", default="carevoice_faqs")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--chat-model", default=os.getenv("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    parser.add_argument("--eval-model", default=os.getenv("OPENROUTER_EVAL_MODEL", DEFAULT_EVAL_MODEL))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("--top-k and --candidate-k must be at least 1")
    try:
        run(
            golden_path=args.golden_set,
            qdrant_path=args.db,
            collection_name=args.collection,
            embedding_model=args.embedding_model,
            chat_model=args.chat_model,
            eval_model=args.eval_model,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            scores_path=args.scores,
            report_path=args.report,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    except httpx.HTTPStatusError as exc:
        print(
            f"OpenRouter returned HTTP {exc.response.status_code}; "
            "check account credits, model access, and rate limits.",
            file=sys.stderr,
        )
        return 1
    except TimeoutError:
        print("Evaluation timed out while waiting for an OpenRouter/RAGAS request.", file=sys.stderr)
        return 1
    except JudgeAPIError as exc:
        print(
            f"OpenRouter judge returned HTTP {exc.status_code}; "
            "check account credits, model access, and rate limits.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
