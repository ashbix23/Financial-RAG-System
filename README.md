# RAG Production System

A production-ready **Retrieval-Augmented Generation (RAG)** system for financial documents. Upload PDFs, TXT, or HTML and ask grounded questions; every factual claim is cited back to its source. Uses **hybrid retrieval** (Pinecone dense + BM25 keyword, fused with RRF), **Cohere reranking**, and **Claude Haiku 4.5** for answer generation — all evaluated with **RAGAS** against a golden Q&A dataset.

## Features

- **Hybrid retrieval** — dense vector search (Pinecone + BGE-Small) combined with **BM25** keyword search via Reciprocal Rank Fusion (RRF), then **Cohere reranking** on the merged candidates.
- **Inline citations** — every chunk passed to Claude is labeled `[doc-N]`; the model cites each factual claim, and only the sources actually referenced are returned to the UI.
- **RAGAS evaluation** — full evaluation harness measuring `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall`, scored by Claude.
- **Golden dataset generator** — Claude-driven pipeline that parses 10-K filings into chunks and generates Q&A pairs with difficulty/type labels, grounded strictly in the source text.
- **Document ingestion** — upload PDF/TXT/HTML; chunked, embedded with BGE-Small, upserted to Pinecone, and added to the in-memory BM25 index.
- **Multi-tenancy** — data is isolated by `user_id`; each user only sees their own documents (Pinecone metadata filter + per-user BM25 corpus).
- **Web UI** — chat interface at `/` that renders inline `[doc-N]` citations as clickable source pills.

## Prerequisites

- **Python 3.11** (or 3.12)
- **Docker** (optional, for containerized run)
- **~4 GB free RAM** during ingestion (PDF parsing with Unstructured + BGE-Small embeddings can peak there for large filings)
- API keys:
  - [Anthropic](https://console.anthropic.com/) (Claude)
  - [Cohere](https://dashboard.cohere.com/) (reranking)
  - [Pinecone](https://app.pinecone.io/) (vector index)

Create a Pinecone index with dimension **384** and metric **cosine** (for BGE-Small). Index name defaults to `financial-rag-index` (configurable via `PINECONE_INDEX_NAME`).

## Quick Start (Local)

1. **Clone and install**

   ```bash
   cd rag-production-system
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Configure environment**

   ```bash
   cp .env.example .env
   # Edit .env and set ANTHROPIC_API_KEY, COHERE_API_KEY, PINECONE_API_KEY
   # Use LLM_MODEL=claude-haiku-4-5 (see .env.example)
   ```

3. **Run the app**

   ```bash
   python -m uvicorn app.main:app --reload --reload-dir app --port 8000
   ```

   Open http://localhost:8000 for the UI, or http://localhost:8000/docs for the API docs.

> **First startup is slow.** The first import of `sentence_transformers` (and transitively `torch`) can take 1–5 minutes on smaller machines as the binaries are loaded from disk. Subsequent starts are under 30 seconds.

## Quick Start (Docker)

```bash
docker-compose up --build
```

The app will be at http://localhost:8000. Ensure `.env` has the required keys and `LLM_MODEL=claude-haiku-4-5`.

## Retrieval Pipeline

```
Query
  ├── Dense search   (Pinecone ANN, BGE-Small, user_id filter)   → top-50
  ├── Sparse search  (BM25Okapi, per-user in-memory)             → top-50
  ├── RRF fusion     (k=60, merges both ranked lists)
  ├── Cohere rerank  (rerank-english-v3.0)                       → top-10
  └── LLM answer     (Claude Haiku 4.5, context tagged [doc-N])
```

Each chunk sent to Claude is prefixed with a `[doc-N]` label and its filename. The system prompt requires inline citations on every factual statement, and the API response only includes sources whose labels actually appear in the answer.

### Example response

Query: *"Where geographically does Apple rely on outsourcing partners?"*

```
# Apple's Geographic Outsourcing Locations
Apple relies on outsourcing partners across multiple regions:

## Primary Manufacturing Locations
Substantially all of Apple's hardware products are manufactured by outsourcing
partners located primarily in [doc-2]:
- China mainland, India, Japan, South Korea, Taiwan, Vietnam

## Broader Geographic Distribution
The Company also sources components from partners in [doc-1]:
- **U.S.**, **Asia**, **Europe** (single-source)

## Key Concentration Risk
A significant concentration of manufacturing is performed by a small number of
outsourcing partners, often in single locations [doc-3].
```
Sources returned: `[doc-1] AAPL-2024.pdf`, `[doc-2] AAPL-2024.pdf`, `[doc-3] AAPL-2024.pdf`

## API Overview

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web UI (chat interface) |
| GET | `/health` | Health check |
| GET | `/docs` | OpenAPI (Swagger) docs |
| POST | `/api/v1/upload` | Upload a document (multipart: `file`, `user_id`) |
| GET | `/api/v1/status/{file_id}` | Check if document processing completed |
| POST | `/api/v1/query` | RAG query (JSON: `query`, `user_id`) — returns `answer` + cited `sources` |

## Evaluation

The `evaluation/` folder contains the full RAGAS harness and a pre-built golden dataset.

### Source documents

Evaluation was built on three 2024 10-K filings: **Apple (AAPL)**, **Microsoft (MSFT)**, and **JPMorgan Chase (JPM)**. The PDFs themselves are git-ignored to keep the repo small — download them from SEC EDGAR into `data/` if you want to regenerate the dataset or run live evaluation:

- AAPL: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=AAPL&type=10-K
- MSFT: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=MSFT&type=10-K
- JPM:  https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=JPM&type=10-K

Save as `data/AAPL-2024.pdf`, `data/MSFT-10K.pdf`, `data/JPM-2024.pdf`.

### Golden dataset

`evaluation/golden_dataset.json` contains **75 Q&A pairs** (25 per filing), each with:

- `question`, `ground_truth_answer`
- `question_type` (factual | comparative | analytical)
- `difficulty` (easy | medium | hard)
- `key_terms`, `source_document`, `source_chunk`

To regenerate from your own documents:

```bash
python evaluation/generate_dataset.py data/AAPL-2024.pdf data/MSFT-10K.pdf data/JPM-2024.pdf \
    --pairs-per-doc 25 \
    --output evaluation/golden_dataset.json
```

### Running RAGAS

Two modes:

```bash
# Offline: use the source_chunk stored in the dataset (no Pinecone required)
python evaluation/evaluate.py --mode offline

# Live: route every question through the full RAG pipeline (requires ingested docs)
python evaluation/evaluate.py --mode live --user-id ragas_eval_user

# Limit to first N questions for a smoke test
python evaluation/evaluate.py --mode offline --limit 10
```

Metrics (all scored by Claude):

| Metric | What it measures |
|--------|------------------|
| `faithfulness` | Is the answer grounded in the retrieved context? (anti-hallucination) |
| `answer_relevancy` | Does the answer actually address the question? |
| `context_precision` | Are the retrieved chunks relevant to the question? |
| `context_recall` | Does the retrieved context cover what the ground truth requires? |

### Sample results

Offline smoke test, n=5 from the golden set (Claude Haiku 4.5 as both generator and RAGAS judge):

| Metric | Score |
|--------|-------|
| faithfulness | 0.910 |
| answer_relevancy | 0.563 |
| context_precision | 0.600 |
| context_recall | 0.600 |

Full results are saved to `evaluation/results.json` with per-question scores.

## Known Limitations

- **Table-heavy content.** Unstructured's PDF parser often splits tables across chunks, so numbers that live in tables (e.g. Apple's weekly share repurchase prices, segment revenue breakdowns) may not be retrieved alongside their column headers. When the number isn't in the retrieved context, the LLM correctly refuses to answer rather than hallucinate — you'll see *"Information not available in current documents."*
- **First-run latency.** `sentence_transformers` / `torch` can take minutes on a cold import, especially on 8 GB machines. This is a one-time cost per terminal session.
- **BM25 is in-memory.** The index rebuilds from `data/bm25_index.json` on startup. Single-node only; horizontal scaling would need a shared store.
- **No streaming.** Claude responses are returned whole. Streaming support is a future enhancement.

## Configuration

Key settings are in `.env` (see `.env.example`). Important:

- **LLM_MODEL**: Use `claude-haiku-4-5`.
- **PINECONE_INDEX_NAME**, **PINECONE_DIMENSION** (384), **PINECONE_METRIC** (cosine) must match your Pinecone index.
- **CHUNK_SIZE**, **CHUNK_OVERLAP**, **RETRIEVAL_LIMIT**, **RERANK_LIMIT** control chunking and retrieval.

## Project Layout

```
rag-production-system/
├── app/
│   ├── main.py                     # FastAPI app (loads BM25 index on startup)
│   ├── api/v1/
│   │   ├── chat.py                 # /query — returns answer + cited sources
│   │   └── ingest.py               # /upload, /status
│   ├── core/config.py
│   ├── services/
│   │   ├── document.py             # Parse + chunk
│   │   ├── vector.py               # Embed + upsert to Pinecone + add to BM25
│   │   ├── bm25.py                 # Per-user BM25 index with disk persistence
│   │   ├── embeddings.py           # Shared SentenceTransformer singleton
│   │   ├── search.py               # Hybrid retrieval (dense + BM25 + RRF + rerank)
│   │   └── llm.py                  # Claude + [doc-N] citation extraction
│   └── static/index.html           # Chat UI with source pills
├── evaluation/
│   ├── generate_dataset.py         # Golden dataset generator (Claude)
│   ├── evaluate.py                 # RAGAS harness (live/offline modes)
│   └── golden_dataset.json         # 75 Q&A pairs (AAPL / MSFT / JPM 10-Ks)
├── tests/
│   └── test_isolation.py           # Multi-tenancy isolation test
├── data/                           # PDFs + BM25 index (git-ignored)
├── Dockerfile, docker-compose.yaml, cloudbuild.yaml, deploy-cloud-run.sh
├── requirements.txt
└── DEPLOYMENT.md
```

## License

MIT. See [LICENSE](LICENSE).
