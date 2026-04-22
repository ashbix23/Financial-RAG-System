#!/usr/bin/env python3
"""Generate a golden Q&A dataset from financial documents using Claude.

Parses each document into chunks, samples a representative subset, then calls
Claude to generate question-answer pairs grounded strictly in each chunk.
Results are saved incrementally so progress is not lost if the script is
interrupted.

Recommended documents (download as PDF from SEC EDGAR):
  Apple 10-K 2024:    https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=AAPL&type=10-K
  Microsoft 10-K 2024:https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=MSFT&type=10-K
  JPMorgan 10-K 2024: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=JPM&type=10-K

Usage:
    python evaluation/generate_dataset.py apple_10k.pdf msft_10k.pdf jpmorgan_10k.pdf
    python evaluation/generate_dataset.py *.pdf --pairs-per-doc 30
    python evaluation/generate_dataset.py report.pdf --output evaluation/my_dataset.json
"""

import argparse
import json
import os
import random
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(_PROJECT_ROOT, ".env"))

import anthropic
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from pypdf import PdfReader

from app.core.config import settings


_SYSTEM_PROMPT = (
    "You are a financial analyst creating rigorous evaluation data for a RAG system. "
    "Generate question-answer pairs that test precise information retrieval. "
    "Every question must be answerable solely from the provided chunk — never use "
    "external knowledge. Answers must quote or closely paraphrase the chunk."
)

_USER_PROMPT = """\
Given this chunk from the document '{filename}', generate exactly {n} Q&A pair(s).

CHUNK:
{chunk_text}

Requirements:
- Questions must be answerable ONLY from the text above
- Answers must be specific and verifiable (quote numbers, names, dates exactly)
- Cover a mix of types: factual (direct lookup), comparative (X vs Y), analytical (implications)
- Vary difficulty: easy (one sentence lookup), medium (requires combining two facts), hard (requires inference)

Respond with a JSON array ONLY — no markdown fences, no explanation:
[
  {{
    "question": "...",
    "ground_truth_answer": "...",
    "question_type": "factual|comparative|analytical",
    "difficulty": "easy|medium|hard",
    "key_terms": ["term1", "term2"]
  }}
]
"""


def _sample_chunks(chunks: list[dict], target: int) -> list[dict]:
    """Return a stratified sample, preferring longer (richer) chunks."""
    if len(chunks) <= target:
        return list(chunks)
    sorted_by_length = sorted(chunks, key=lambda c: len(c["text"]), reverse=True)
    top_n = int(target * 0.6)
    rest_n = target - top_n
    top = sorted_by_length[:top_n]
    remainder = sorted_by_length[top_n:]
    rest = random.sample(remainder, min(rest_n, len(remainder)))
    combined = top + rest
    random.shuffle(combined)
    return combined


def _generate_pairs(
    client: anthropic.Anthropic,
    chunk: dict,
    filename: str,
    n: int,
    model: str,
    max_retries: int = 2,
) -> list[dict]:
    """Call Claude to generate n Q&A pairs for a single chunk. Returns [] on failure."""
    prompt = _USER_PROMPT.format(
        filename=filename,
        chunk_text=chunk["text"][:3000],
        n=n,
    )
    for attempt in range(max_retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=2048,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                parts = raw.split("```")
                if len(parts) > 1:
                    inner = parts[1]
                    # Drop an optional language tag ("json") on the first line
                    if inner.startswith("json"):
                        inner = inner[4:]
                    raw = inner.strip()
            pairs = json.loads(raw)
            for p in pairs:
                p["source_document"] = filename
                p["source_chunk"] = chunk["text"][:500]
            return pairs
        except (json.JSONDecodeError, IndexError) as e:
            if attempt < max_retries:
                logger.warning(f"JSON parse error (attempt {attempt + 1}/{max_retries + 1}): {e} — retrying...")
                time.sleep(1)
            else:
                logger.error(f"Giving up on chunk after {max_retries + 1} attempts.")
                return []
        except anthropic.APIError as e:
            logger.error(f"Anthropic API error: {e}")
            return []
    return []


def _extract_chunks(doc_path: str) -> list[dict]:
    """Extract text from a PDF/TXT/HTML and split into chunks."""
    ext = os.path.splitext(doc_path)[1].lower()
    filename = os.path.basename(doc_path)

    if ext == ".pdf":
        reader = PdfReader(doc_path)
        full_text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    elif ext in (".txt", ".html", ".htm"):
        with open(doc_path, "r", encoding="utf-8", errors="ignore") as f:
            full_text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts = splitter.split_text(full_text)
    return [{"id": f"{filename}#chunk{i}", "text": t} for i, t in enumerate(texts) if t.strip()]


def _process_document(
    client: anthropic.Anthropic,
    doc_path: str,
    pairs_per_doc: int,
    sample_size: int,
    model: str,
) -> list[dict]:
    """Parse a document into chunks, sample, and generate Q&A pairs."""
    filename = os.path.basename(doc_path)
    logger.info(f"Parsing {filename}...")

    chunks = _extract_chunks(doc_path)

    if not chunks:
        logger.warning(f"No chunks extracted from {filename} — skipping.")
        return []

    logger.info(f"  {len(chunks)} chunks extracted. Sampling {min(sample_size, len(chunks))}.")
    sampled = _sample_chunks(chunks, sample_size)

    # Distribute pairs evenly across sampled chunks (at least 1 per chunk)
    pairs_per_chunk = max(1, round(pairs_per_doc / len(sampled)))

    all_pairs: list[dict] = []
    for i, chunk in enumerate(sampled, 1):
        remaining = pairs_per_doc - len(all_pairs)
        if remaining <= 0:
            break
        n = min(pairs_per_chunk, remaining)
        logger.info(f"  [{i}/{len(sampled)}] Generating {n} pair(s) from chunk ({len(chunk['text'])} chars)...")
        pairs = _generate_pairs(client, chunk, filename, n, model)
        all_pairs.extend(pairs)

    logger.info(f"  Done: {len(all_pairs)} Q&A pairs for {filename}.")
    return all_pairs[:pairs_per_doc]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a golden Q&A evaluation dataset from financial documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("documents", nargs="+", help="Paths to documents (PDF, TXT, or HTML)")
    parser.add_argument(
        "--output",
        default="evaluation/golden_dataset.json",
        help="Output JSON path (default: evaluation/golden_dataset.json)",
    )
    parser.add_argument(
        "--pairs-per-doc",
        type=int,
        default=20,
        help="Q&A pairs to generate per document (default: 20)",
    )
    parser.add_argument(
        "--sample-chunks",
        type=int,
        default=30,
        help="Chunks to sample per document (default: 30)",
    )
    parser.add_argument(
        "--model",
        default=settings.LLM_MODEL,
        help=f"Claude model to use for generation (default: {settings.LLM_MODEL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for chunk sampling reproducibility (default: 42)",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    missing = [p for p in args.documents if not os.path.isfile(p)]
    if missing:
        for path in missing:
            logger.error(f"File not found: {path}")
        sys.exit(1)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("ANTHROPIC_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    output_dir = os.path.dirname(args.output) or "."
    os.makedirs(output_dir, exist_ok=True)

    all_pairs: list[dict] = []

    for doc_path in args.documents:
        pairs = _process_document(
            client=client,
            doc_path=doc_path,
            pairs_per_doc=args.pairs_per_doc,
            sample_size=args.sample_chunks,
            model=args.model,
        )
        all_pairs.extend(pairs)

        # Save after each document so progress is never lost
        with open(args.output, "w") as f:
            json.dump(all_pairs, f, indent=2)
        logger.info(f"Saved {len(all_pairs)} pairs total → {args.output}\n")

    logger.info(f"Complete. {len(all_pairs)} Q&A pairs across {len(args.documents)} document(s).")
    logger.info(f"Dataset saved to: {args.output}")


if __name__ == "__main__":
    main()
