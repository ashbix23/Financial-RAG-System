"""Hybrid semantic + keyword search with Cohere reranking for RAG retrieval."""

from dataclasses import dataclass, field

import cohere
from loguru import logger
from pinecone import Pinecone

from app.core.config import settings
from app.services.bm25 import bm25_index
from app.services.embeddings import get_embedding_model


@dataclass
class RetrievalResult:
    """Output of the hybrid retrieval pipeline."""

    context: str
    # Each entry: {"label": "[doc-1]", "filename": "report.pdf"}
    sources: list[dict] = field(default_factory=list)


def _rrf(
    dense: list[dict],
    sparse: list[dict],
    k: int = 60,
) -> list[dict]:
    """Merge two ranked result lists with Reciprocal Rank Fusion.

    Each document's RRF score is the sum of 1/(k + rank) across every list
    it appears in. k=60 is the standard default from the original RRF paper.
    """
    scores: dict[str, float] = {}
    meta: dict[str, dict] = {}  # id -> {text, filename}

    for rank, result in enumerate(dense):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        meta[doc_id] = {"text": result["text"], "filename": result.get("filename", "unknown")}

    for rank, result in enumerate(sparse):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        if doc_id not in meta:
            meta[doc_id] = {"text": result["text"], "filename": result.get("filename", "unknown")}

    return [
        {"id": doc_id, "text": meta[doc_id]["text"], "filename": meta[doc_id]["filename"]}
        for doc_id in sorted(scores, key=lambda x: scores[x], reverse=True)
    ]


class SearchService:
    """Hybrid retrieval: Pinecone dense + BM25 keyword, fused with RRF, reranked by Cohere.

    Pipeline:
      1. Embed the query with SentenceTransformer (shared singleton).
      2. Dense search: Pinecone ANN filtered by user_id.
      3. Keyword search: in-memory BM25 index for the same user.
      4. RRF: merge both ranked lists into a single ordering.
      5. Cohere rerank: re-score the merged candidates and return the top-N.
      6. Label each final chunk as [doc-N] for inline citation.
    """

    def __init__(self) -> None:
        """Initialize Cohere client and Pinecone index (embedding model loaded lazily on first use)."""
        self.cohere_client = cohere.Client(api_key=settings.COHERE_API_KEY)
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = self.pc.Index(settings.PINECONE_INDEX_NAME)
        logger.info("Search service initialized.")

    def get_context(self, query: str, user_id: str) -> RetrievalResult:
        """Run the hybrid retrieval pipeline and return labeled context + source list.

        Fetches up to RETRIEVAL_LIMIT candidates from both dense and BM25 search,
        merges with RRF, reranks to RERANK_LIMIT with Cohere, then labels each
        chunk as [doc-N] for Claude to cite inline.

        Args:
            query: User search query.
            user_id: Tenant ID for metadata filtering.

        Returns:
            RetrievalResult with labeled context string and sources list,
            or empty context/sources if no matches found.
        """
        try:
            # 1. Dense search (Pinecone)
            logger.debug(f"Generating embedding for query: {query[:50]}...")
            query_emb = get_embedding_model().encode(query, convert_to_numpy=True).tolist()

            logger.debug(f"Querying Pinecone (dense) with user_id filter: {user_id}")
            pinecone_results = self.index.query(
                vector=query_emb,
                top_k=settings.RETRIEVAL_LIMIT,
                include_metadata=True,
                filter={"user_id": {"$eq": user_id}},
            )
            dense_results = [
                {
                    "id": m["id"],
                    "text": m["metadata"].get("text", ""),
                    "filename": m["metadata"].get("filename", "unknown"),
                    "score": m["score"],
                }
                for m in pinecone_results.get("matches", [])
                if m["metadata"].get("text")
            ]
            logger.info(f"Dense search: {len(dense_results)} candidates from Pinecone.")

            # 2. Keyword search (BM25)
            bm25_results = bm25_index.search(query, user_id, top_k=settings.RETRIEVAL_LIMIT)
            logger.info(f"BM25 search: {len(bm25_results)} candidates from keyword index.")

            if not dense_results and not bm25_results:
                logger.info(f"No matches found for query: {query[:50]}... (user_id: {user_id})")
                return RetrievalResult(context="", sources=[])

            # 3. RRF fusion
            merged = _rrf(dense_results, bm25_results)
            logger.info(f"RRF merged {len(merged)} unique candidates.")

            # 4. Cohere rerank
            texts = [r["text"] for r in merged]
            logger.debug(f"Reranking {len(texts)} chunks with Cohere...")
            reranked = self.cohere_client.rerank(
                query=query,
                documents=texts,
                top_n=settings.RERANK_LIMIT,
                model=settings.COHERE_RERANK_MODEL,
            )
            final_chunks = [merged[r.index] for r in reranked.results]

            logger.info(
                f"Hybrid retrieval complete: {len(merged)} candidates → "
                f"{len(final_chunks)} after Cohere rerank."
            )

            # 5. Label each chunk as [doc-N] for inline citation
            sources = []
            context_parts = []
            for i, chunk in enumerate(final_chunks):
                label = f"[doc-{i + 1}]"
                sources.append({"label": label, "filename": chunk["filename"]})
                context_parts.append(f"{label} {chunk['filename']}\n{chunk['text']}")

            return RetrievalResult(
                context="\n\n---\n\n".join(context_parts),
                sources=sources,
            )

        except Exception as e:
            logger.error(f"Error in hybrid retrieval pipeline: {str(e)}", exc_info=True)
            raise


search_service = SearchService()
