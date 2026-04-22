#!/usr/bin/env python3
"""Evaluate the RAG pipeline using RAGAS metrics scored by Claude.

Two modes:
  live     — runs each question through the real RAG pipeline (Pinecone + BM25 +
             Cohere + Claude). Requires the source documents to be ingested first.
  offline  — uses the source_chunk stored in golden_dataset.json as the context,
             then generates an answer with Claude. Works without Pinecone.

Metrics (all scored by Claude Haiku via RAGAS):
  faithfulness       — answer is grounded in retrieved context (anti-hallucination)
  answer_relevancy   — answer actually addresses the question
  context_precision  — retrieved chunks are relevant to the question
  context_recall     — retrieved context covers what the ground truth requires

Usage:
    python evaluation/evaluate.py                          # offline, all questions
    python evaluation/evaluate.py --mode live              # live RAG pipeline
    python evaluation/evaluate.py --limit 20               # first 20 questions only
    python evaluation/evaluate.py --output eval_out.json   # custom output path
"""

import argparse
import asyncio
import json
import os
import re
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(_PROJECT_ROOT, ".env"))

from datasets import Dataset
from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import HuggingFaceEmbeddings
from loguru import logger
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from app.core.config import settings
from app.services.llm import llm_service
from app.services.search import search_service


# ---------------------------------------------------------------------------
# RAG pipeline helpers
# ---------------------------------------------------------------------------

def _split_labeled_context(labeled_context: str) -> list[str]:
    """Extract plain chunk texts from the [doc-N] labeled context string."""
    chunks = []
    for part in labeled_context.split("\n\n---\n\n"):
        cleaned = re.sub(r"^\[doc-\d+\] .+\n", "", part).strip()
        if cleaned:
            chunks.append(cleaned)
    return chunks


async def _live_pipeline(question: str, user_id: str) -> tuple[str, list[str]]:
    """Run the full RAG pipeline and return (answer, context_chunks)."""
    retrieval = search_service.get_context(query=question, user_id=user_id)
    if not retrieval.context:
        return "I couldn't find any relevant documents.", []
    context_chunks = _split_labeled_context(retrieval.context)
    answer, _ = await llm_service.generate_answer(
        query=question,
        context=retrieval.context,
        sources=retrieval.sources,
    )
    return answer, context_chunks


async def _offline_pipeline(question: str, source_chunk: str) -> tuple[str, list[str]]:
    """Generate an answer using the stored source chunk as context (no retrieval)."""
    # Wrap the stored chunk as a single [doc-1] labeled context
    labeled = f"[doc-1] source_document\n{source_chunk}"
    sources = [{"label": "[doc-1]", "filename": "source_document"}]
    answer, _ = await llm_service.generate_answer(
        query=question,
        context=labeled,
        sources=sources,
    )
    return answer, [source_chunk]


async def _collect_results(
    golden: list[dict],
    mode: str,
    user_id: str,
) -> tuple[list[str], list[str], list[list[str]], list[str]]:
    """Run the chosen pipeline for all questions and collect RAGAS inputs."""
    questions, answers, contexts, ground_truths = [], [], [], []

    for i, item in enumerate(golden, 1):
        q = item["question"]
        logger.info(f"[{i}/{len(golden)}] {q[:70]}...")

        if mode == "live":
            answer, chunks = await _live_pipeline(q, user_id)
        else:
            answer, chunks = await _offline_pipeline(q, item.get("source_chunk", ""))

        questions.append(q)
        answers.append(answer)
        contexts.append(chunks if chunks else ["No context retrieved."])
        ground_truths.append(item["ground_truth_answer"])

    return questions, answers, contexts, ground_truths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline with RAGAS metrics scored by Claude.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["live", "offline"],
        default="offline",
        help="live = real RAG pipeline; offline = use stored source chunks (default: offline)",
    )
    parser.add_argument(
        "--dataset",
        default="evaluation/golden_dataset.json",
        help="Path to golden dataset JSON (default: evaluation/golden_dataset.json)",
    )
    parser.add_argument(
        "--output",
        default="evaluation/results.json",
        help="Path to save full results JSON (default: evaluation/results.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions (default: all)",
    )
    parser.add_argument(
        "--user-id",
        default="ragas_eval_user",
        help="user_id used for live Pinecone queries (default: ragas_eval_user)",
    )
    parser.add_argument(
        "--model",
        default=settings.LLM_MODEL,
        help=f"Claude model for RAGAS scoring (default: {settings.LLM_MODEL})",
    )
    args = parser.parse_args()

    # Load dataset
    dataset_path = os.path.join(_PROJECT_ROOT, args.dataset) if not os.path.isabs(args.dataset) else args.dataset
    with open(dataset_path) as f:
        golden = json.load(f)
    if args.limit:
        golden = golden[: args.limit]
    logger.info(f"Loaded {len(golden)} questions from {args.dataset} (mode: {args.mode})")

    # Run pipeline
    questions, answers, contexts, ground_truths = asyncio.run(
        _collect_results(golden, args.mode, args.user_id)
    )

    # Build RAGAS Dataset
    ragas_dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    # Configure RAGAS to use Claude + BGE-Small embeddings
    logger.info(f"Configuring RAGAS with Claude ({args.model}) and BGE-Small embeddings...")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_key:
        logger.error("ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    ragas_llm = LangchainLLMWrapper(
        ChatAnthropic(model=args.model, api_key=anthropic_key, timeout=60)
    )
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)
    )

    # Run RAGAS evaluation
    logger.info("Running RAGAS evaluation — this may take a few minutes...")
    result = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    # Save results. Newer RAGAS versions return per-sample score lists instead of a
    # scalar mean, so aggregate from the dataframe (ignoring NaN from failed samples).
    scores_df = result.to_pandas()

    def _mean(col: str) -> float:
        if col not in scores_df.columns:
            return 0.0
        return round(float(scores_df[col].dropna().mean() or 0.0), 4)

    summary = {
        "mode": args.mode,
        "model": args.model,
        "num_questions": len(golden),
        "faithfulness": _mean("faithfulness"),
        "answer_relevancy": _mean("answer_relevancy"),
        "context_precision": _mean("context_precision"),
        "context_recall": _mean("context_recall"),
    }
    output = {"summary": summary, "per_question": scores_df.to_dict(orient="records")}

    output_path = os.path.join(_PROJECT_ROOT, args.output) if not os.path.isabs(args.output) else args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Print summary table
    print("\n" + "=" * 45)
    print(f"  RAGAS Results  ({args.mode} mode, n={len(golden)})")
    print("=" * 45)
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    for m in metrics:
        score = summary[m]
        bar = "█" * int(score * 30)
        print(f"  {m:<22} {score:.3f}  {bar}")
    print("=" * 45)
    print(f"  Full results → {args.output}\n")


if __name__ == "__main__":
    main()
