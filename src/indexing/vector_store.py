"""
FAISS vector store module.
Builds, saves, loads, and searches a FAISS index for similarity search.
Uses IndexFlatIP (inner product) which equals cosine similarity on
L2-normalised vectors.
"""

import logging
from pathlib import Path

import faiss
import numpy as np

from src.utils.helpers import INDEX_DIR, PROCESSED_DIR, ensure_dir

logger = logging.getLogger(__name__)


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index from embeddings.

    Since embeddings are L2-normalised, inner product = cosine similarity.

    Args:
        embeddings: NumPy array of shape (n, dim), float32, L2-normalised.

    Returns:
        Populated FAISS IndexFlatIP.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {embeddings.shape}")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    logger.info(
        "Built FAISS index — %d vectors, dimension %d",
        index.ntotal, dim,
    )
    return index


def save_index(index: faiss.IndexFlatIP, path: Path | None = None) -> None:
    if path is None:
        from pathlib import Path
        path = Path("faiss.index")

    ensure_dir(path.parent)
    # Serialize to avoid FAISS C++ IO issues with Windows Unicode paths
    index_bytes = faiss.serialize_index(index)
    path.write_bytes(index_bytes.tobytes())
    logger.info("FAISS index saved → %s", path)


def load_index(path: Path | None = None) -> faiss.IndexFlatIP:
   
    if path is None:
        path = INDEX_DIR / "faiss.index"

    if not path.exists():
        raise FileNotFoundError(f"FAISS index not found at {path}")

    # Deserialize to avoid FAISS C++ IO issues with Windows Unicode paths
    index_bytes = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    index = faiss.deserialize_index(index_bytes)
    logger.info("FAISS index loaded — %d vectors", index.ntotal)
    return index


def search_index(
    index: faiss.IndexFlatIP,
    query_vector: np.ndarray,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    query_vector = query_vector.astype(np.float32)

    # Clamp top_k to index size
    top_k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, top_k)
    return scores, indices


def build_and_save(
    embeddings_path: Path | None = None,
    index_path: Path | None = None,
) -> faiss.IndexFlatIP:
    if embeddings_path is None:
        embeddings_path = PROCESSED_DIR / "embeddings.npy"
    if index_path is None:
        index_path = INDEX_DIR / "faiss.index"

    # Carregar embeddings
    embeddings = np.load(embeddings_path)
    logger.info("Loaded embeddings: %s", embeddings.shape)

    # Construir índice
    index = build_index(embeddings)

    # Salvar índice
    save_index(index, index_path)

    return index
