"""LLM answer generation via Anthropic Claude."""

import re

import anthropic
from loguru import logger

from app.core.config import settings


class LLMService:
    """Generate RAG answers using Claude with inline [doc-N] citations."""

    def __init__(self) -> None:
        """Initialize the async Anthropic client and system prompt."""
        self.client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)

        self.system_prompt = (
            "You are a financial RAG Analysis Agent powered by Claude Haiku 4.5. "
            "Your goal is to provide lightning-fast, highly accurate responses based "
            "strictly on the provided context.\n\n"
            "OPERATING GUIDELINES:\n"
            "1. CONTEXTUAL FIDELITY: Only use information from the provided <context> tags. "
            "If the answer isn't there, say: 'Information not available in current documents.'\n"
            "2. CITATIONS: Each context chunk is labeled [doc-N] with its source filename. "
            "Cite the relevant label inline immediately after each factual claim, "
            "e.g. 'Revenue grew 15% [doc-1] driven by...'. "
            "Every factual statement must have at least one citation.\n"
            "3. FORMATTING: Use Markdown headers and bullet points for readability.\n"
            "4. PRECISION: Use exact numerical values from the context — never round unless specified.\n"
            "5. NO FILLER: Do not say 'Based on the documents...' or 'I hope this helps.' "
            "Start the answer immediately."
        )

    @staticmethod
    def _extract_cited_sources(answer: str, sources: list[dict]) -> list[dict]:
        """Return deduplicated sources whose [doc-N] label appears in the answer.

        Preserves the order in which labels first appear.
        """
        label_map = {s["label"]: s for s in sources}
        seen: set[str] = set()
        cited: list[dict] = []
        for label in re.findall(r'\[doc-\d+\]', answer):
            if label in label_map and label not in seen:
                seen.add(label)
                cited.append(label_map[label])
        return cited

    async def generate_answer(
        self, query: str, context: str, sources: list[dict]
    ) -> tuple[str, list[dict]]:
        """Call Claude with labeled context, then extract which sources were cited.

        Args:
            query: User question.
            context: Labeled context string from RetrievalResult (chunks prefixed with [doc-N]).
            sources: Full source list from RetrievalResult for citation lookup.

        Returns:
            Tuple of (answer string, cited sources list). On API errors, returns a
            SERVICE_ERROR message with an empty sources list.
        """
        try:
            logger.info(f"Invoking Claude for query: {query[:50]}...")

            prompt_content = (
                f"Here is the retrieved document context:\n"
                f"<context>\n{context}\n</context>\n\n"
                f"USER QUESTION: {query}"
            )

            response = await self.client.messages.create(
                model=settings.LLM_MODEL,
                max_tokens=1024,
                temperature=0.0,
                system=self.system_prompt,
                messages=[{"role": "user", "content": prompt_content}],
            )

            answer = response.content[0].text
            cited_sources = self._extract_cited_sources(answer, sources)
            logger.info(f"Answer generated. Citations found: {[s['label'] for s in cited_sources]}")
            return answer, cited_sources

        except anthropic.APIError as e:
            try:
                status_code = getattr(e, 'status_code', None)
            except Exception:
                status_code = None
            try:
                logger.error("Anthropic API error (see traceback)", exc_info=True)
            except Exception:
                pass
            if status_code == 404:
                msg = f"SERVICE_ERROR: Model '{settings.LLM_MODEL}' not found. Please check your model configuration."
            else:
                msg = "SERVICE_ERROR: Unable to generate a response. Please try again or check the server logs."
            return msg, []

        except (KeyError, AttributeError, TypeError) as e:
            logger.error(
                f"Error parsing API response or error object: {type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return "SERVICE_ERROR: Unable to generate a response. Please try again or check the server logs.", []

        except Exception as e:
            logger.error(
                f"Unexpected error in LLM service: {type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return f"SERVICE_ERROR: Unable to generate a response. Error: {str(e)[:100]}", []


llm_service = LLMService()
