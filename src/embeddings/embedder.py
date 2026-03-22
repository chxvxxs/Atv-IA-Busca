"""
Embedding generation module.
Loads a sentence-transformers model and encodes text chunks into
L2-normalised vectors for cosine similarity search.
"""

import logging
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.helpers import (
    PROCESSED_DIR,
    ensure_dir,
    get_env,
    load_json,
)

logger = logging.getLogger(__name__)


def load_model(model_name: str | None = None) -> SentenceTransformer:
    """
    Load a sentence-transformers model.

    Args:
        model_name: HuggingFace model name.
                    Defaults to EMBEDDING_MODEL env var or 'all-MiniLM-L6-v2'.

    Returns:
        Loaded SentenceTransformer model.
    """
    if model_name is None:
        model_name = get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)
    logger.info("Model loaded — dimension: %d", model.get_sentence_embedding_dimension())
    return model


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 64,
    normalize: bool = True,
) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        model: Loaded SentenceTransformer model.
        batch_size: Encoding batch size.
        normalize: Whether to L2-normalise embeddings (for cosine similarity).

    Returns:
        NumPy array of shape (n_texts, embedding_dim), float32.
    """
    logger.info("Generating embeddings for %d texts...", len(texts))

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )

    embeddings = embeddings.astype(np.float32)
    logger.info("Embeddings shape: %s", embeddings.shape)
    return embeddings


def embed_and_save(
    chunks_path: Path | None = None,
    embeddings_path: Path | None = None,
    model_name: str | None = None,
) -> np.ndarray:
    """
    Full embedding pipeline: load chunks → encode → save to disk.

    Args:
        chunks_path: Path to the chunks JSON file.
                     Defaults to data/processed/chunks.json.
        embeddings_path: Path to save the embeddings .npy file.
                         Defaults to data/processed/embeddings.npy.
        model_name: Optional model override.

    Returns:
        NumPy array of embeddings.
    """
    if chunks_path is None:
        chunks_path = PROCESSED_DIR / "chunks.json"
    if embeddings_path is None:
        embeddings_path = PROCESSED_DIR / "embeddings.npy"

    # Load chunk data
    chunks = load_json(chunks_path)
    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        raise ValueError("No text chunks found to embed.")

    # Generate embeddings
    model = load_model(model_name)
    embeddings = generate_embeddings(texts, model)

    # Save embeddings
    ensure_dir(embeddings_path.parent)
    np.save(embeddings_path, embeddings)
    logger.info("Embeddings saved → %s", embeddings_path)

    return embeddings
