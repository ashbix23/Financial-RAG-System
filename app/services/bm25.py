"""BM25 keyword index for hybrid retrieval.

Stores a per-user corpus in memory and persists it to disk as JSON so the
index survives restarts. On startup, load() rebuilds the BM25 models from
the saved corpus without re-ingesting documents.
"""

import json
import os
from typing import Any

from loguru import logger
from rank_bm25 import BM25Okapi


class BM25Index:
    """Per-user BM25 index with file persistence."""

    _PERSIST_PATH = os.path.join("data", "bm25_index.json")

    def __init__(self) -> None:
        self._corpus: dict[str, list[dict[str, str]]] = {}
        self._models: dict[str, BM25Okapi] = {}

    def load(self) -> None:
        """Load corpus from disk and rebuild BM25 models for all users."""
        if not os.path.exists(self._PERSIST_PATH):
            logger.info("No BM25 index on disk; starting fresh.")
            return
        try:
            with open(self._PERSIST_PATH, "r") as f:
                self._corpus = json.load(f)
            for user_id in self._corpus:
                self._rebuild_model(user_id)
            total = sum(len(v) for v in self._corpus.values())
            logger.info(f"BM25 index loaded: {len(self._corpus)} users, {total} chunks.")
        except Exception:
            logger.warning("Failed to load BM25 index; starting fresh.", exc_info=True)
            self._corpus = {}

    def add_chunks(self, user_id: str, chunks: list[dict[str, Any]]) -> None:
        """Add chunks to the user's corpus, rebuild the model, and persist."""
        if user_id not in self._corpus:
            self._corpus[user_id] = []
        existing_ids = {c["id"] for c in self._corpus[user_id]}
        new_chunks = [
            {"id": c["id"], "text": c["text"], "filename": c["metadata"].get("filename", "unknown")}
            for c in chunks
            if c["id"] not in existing_ids
        ]
        if not new_chunks:
            return
        self._corpus[user_id].extend(new_chunks)
        self._rebuild_model(user_id)
        self._save()
        logger.info(f"BM25: added {len(new_chunks)} chunks for user '{user_id}'.")

    def search(self, query: str, user_id: str, top_k: int = 20) -> list[dict[str, Any]]:
        """Return top-K chunks ranked by BM25 score for this user.

        Returns an empty list if the user has no indexed documents or no
        chunks score above zero.
        """
        model = self._models.get(user_id)
        if model is None:
            return []
        tokens = query.lower().split()
        scores = model.get_scores(tokens)
        corpus = self._corpus[user_id]
        ranked = sorted(
            ((i, float(s)) for i, s in enumerate(scores) if s > 0),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        return [
            {"id": corpus[i]["id"], "text": corpus[i]["text"], "filename": corpus[i].get("filename", "unknown"), "score": score}
            for i, score in ranked
        ]

    def _rebuild_model(self, user_id: str) -> None:
        corpus = self._corpus.get(user_id, [])
        if corpus:
            tokenized = [c["text"].lower().split() for c in corpus]
            self._models[user_id] = BM25Okapi(tokenized)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._PERSIST_PATH) or ".", exist_ok=True)
        try:
            with open(self._PERSIST_PATH, "w") as f:
                json.dump(self._corpus, f)
        except Exception:
            logger.warning("Failed to persist BM25 index.", exc_info=True)


bm25_index = BM25Index()
