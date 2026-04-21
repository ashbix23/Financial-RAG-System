"""RAG query API: retrieve context, rerank, and generate answers with citations."""

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel

from app.services.llm import llm_service
from app.services.search import search_service

router = APIRouter()


class ChatRequest(BaseModel):
    """Request body for RAG query endpoint."""

    query: str
    user_id: str = "default_user"


class Source(BaseModel):
    """A source document cited in the answer."""

    label: str      # e.g. "[doc-1]"
    filename: str   # e.g. "annual_report.pdf"


class ChatResponse(BaseModel):
    """Response body for RAG query endpoint."""

    answer: str
    sources: list[Source] = []
    status: str = "success"


@router.post("/query", response_model=ChatResponse)
async def query_rag(request: ChatRequest):
    """Run the RAG pipeline: retrieve, rerank, generate, and return citations.

    Fetches relevant chunks from Pinecone + BM25 (filtered by user_id), fuses
    with RRF, reranks with Cohere, then generates a cited answer via Claude.
    The response includes a deduplicated list of sources that were actually
    cited in the answer.

    Args:
        request: ChatRequest with query and user_id.

    Returns:
        ChatResponse with answer, cited sources, and status.
    """
    try:
        retrieval = search_service.get_context(
            query=request.query,
            user_id=request.user_id,
        )

        if not retrieval.context:
            return ChatResponse(
                answer="I couldn't find any relevant documents to answer your question.",
                sources=[],
            )

        answer, cited_sources = await llm_service.generate_answer(
            query=request.query,
            context=retrieval.context,
            sources=retrieval.sources,
        )

        return ChatResponse(
            answer=answer,
            sources=[Source(**s) for s in cited_sources],
        )

    except Exception as e:
        logger.error(f"Chat request failed: {type(e).__name__}: {str(e)}", exc_info=True)
        raw = str(e)[:200].strip()
        if not raw:
            answer = "An error occurred while processing your query. Please try again."
        elif len(raw) < 50 and (
            (raw.startswith("'") and raw.endswith("'")) or (raw.startswith('"') and raw.endswith('"'))
        ):
            answer = "An error occurred while processing your query. Please try again."
        else:
            answer = f"Error processing your query: {raw}"
        return ChatResponse(answer=answer, sources=[], status="error")
