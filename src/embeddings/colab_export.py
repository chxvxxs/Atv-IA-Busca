"""
Module to load text chunks, generate embeddings, and save the original data 
along with embeddings into a pickle file (embeddings.pkl).
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any

from sentence_transformers import SentenceTransformer

from src.utils.helpers import PROCESSED_DIR, load_json

logger = logging.getLogger(__name__)

def load_chunks(filepath: Path) -> List[Dict[str, Any]]:
    """Loads text chunks from a JSON file."""
    logger.info(f"Loading chunks from '{filepath}'...")
    return load_json(filepath)

def generate_embeddings_with_data(chunks: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2") -> List[Dict[str, Any]]:
    """Generates embeddings and merges them with original chunk data."""
    logger.info(f"Loading embedding model '{model_name}'...")
    try:
        model = SentenceTransformer(model_name)
    except Exception as e:
        logger.error(f"Failed to load model '{model_name}': {e}")
        raise

    texts = [chunk.get("text", "") for chunk in chunks]
    
    if not texts:
        logger.warning("No text found in chunks to embed.")
        return chunks

    logger.info(f"Generating embeddings for {len(texts)} texts...")
    try:
        # Generate embeddings
        embeddings = model.encode(texts, show_progress_bar=True)
        
        logger.info("Embeddings generated successfully. Merging with original data...")
        embedded_chunks = []
        for i, chunk in enumerate(chunks):
            new_chunk = dict(chunk) # Shallow copy
            if "text" in new_chunk:
                new_chunk["embedding"] = embeddings[i]
            embedded_chunks.append(new_chunk)
            
        return embedded_chunks
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {e}")
        raise

def save_pickle(data: List[Dict[str, Any]], filepath: Path) -> None:
    """Saves the data containing chunks and embeddings to a pickle file."""
    logger.info(f"Saving data with embeddings to '{filepath}'...")
    filepath.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Successfully saved to '{filepath}'.")
    except Exception as e:
        logger.error(f"Failed to save to '{filepath}': {e}")
        raise

def process_pipeline() -> None:
    """Runs the complete pipeline: load -> embed -> save pickle."""
    input_file = PROCESSED_DIR / "chunks.json"
    output_file = PROCESSED_DIR / "embeddings.pkl"
    
    try:
        chunks = load_chunks(input_file)
        embedded_chunks = generate_embeddings_with_data(chunks)
        save_pickle(embedded_chunks, output_file)
        logger.info("Pipeline finished successfully.")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    process_pipeline()
