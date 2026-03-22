"""
Semantic search engine module.
Combines the embedding model, FAISS index, and chunk metadata
to perform end-to-end semantic similarity search.
"""

import logging
from pathlib import Path

import numpy as np

from src.embeddings.embedder import generate_embeddings, load_model
from src.indexing.vector_store import load_index, search_index
from src.utils.helpers import (
    INDEX_DIR,
    PROCESSED_DIR,
    get_env,
    get_env_int,
    load_json,
)

logger = logging.getLogger(__name__)


class SearchEngine:
    """
    Semantic search engine that wraps model loading, index loading,
    and chunk lookup into a single query interface.
    """

    def __init__(
        self,
        model_name: str | None = None,
        index_path: Path | None = None,
        chunks_path: Path | None = None,
    ):
        """
        Initialise the search engine by loading the model, index, and chunks.

        Args:
            model_name: Sentence-transformers model name.
            index_path: Path to the FAISS index file.
            chunks_path: Path to the chunks JSON file.
        """
        if model_name is None:
            model_name = get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        if index_path is None:
            index_path = INDEX_DIR / "faiss.index"
        if chunks_path is None:
            chunks_path = PROCESSED_DIR / "chunks.json"

        logger.info("Initialising SearchEngine...")
        self.model = load_model(model_name)
        self.index = load_index(index_path)
        self.chunks = load_json(chunks_path)
        self.default_top_k = get_env_int("TOP_K", 5)

        logger.info(
            "SearchEngine ready — %d chunks indexed",
            len(self.chunks),
        )

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Perform a semantic similarity search.

        Args:
            query: Natural language query string.
            top_k: Number of top results to return.
                   Defaults to TOP_K env var or 5.

        Returns:
            List of result dicts, each containing:
                - rank (int)
                - text (str)
                - source_url (str)
                - title (str)
                - chunk_id (str)
                - chunk_index (int)
                - similarity_score (float)
        """
        if top_k is None:
            top_k = self.default_top_k

        # Embed the query (normalised)
        query_embedding = generate_embeddings([query], self.model, normalize=True)

        # Search the FAISS index
        scores, indices = search_index(self.index, query_embedding, top_k)

        # Build results
        results = []
        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):
            idx = int(idx)
            if idx < 0 or idx >= len(self.chunks):
                continue

            chunk = self.chunks[idx]
            results.append({
                "rank": rank,
                "text": chunk["text"],
                "source_url": chunk.get("source_url", ""),
                "title": chunk.get("title", ""),
                "chunk_id": chunk.get("id", f"chunk_{idx}"),
                "chunk_index": chunk.get("chunk_index", idx),
                "similarity_score": round(float(score), 4),
            })

        return results
