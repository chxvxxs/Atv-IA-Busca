#!/usr/bin/env python3
"""
run.py — Main pipeline runner for the Semantic Text Similarity Search application.

Executes the full pipeline:
    1. Scrape web pages
    2. Clean and chunk text
    3. Generate embeddings
    4. Build and save FAISS index
    5. (Optional) Start the API server

Usage:
    python run.py            # Run pipeline only
    python run.py --serve    # Run pipeline + start API server
"""

import argparse
import logging
import sys

# ─── Configure logging ───
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def run_pipeline() -> None:
    """Execute the full data pipeline: scrape → chunk → embed → index."""

    # ─── Step 0: Load environment variables ───
    from src.utils.helpers import load_env
    load_env()

    # ─── Step 0.1: Garantir que todos os diretórios existam ───
    from src.utils.helpers import DATA_DIR, RAW_DIR, PROCESSED_DIR, INDEX_DIR, ensure_dir
    for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, INDEX_DIR]:
        ensure_dir(d)

    # ─────────────────────────────────────────
    # Step 1: Web Scraping
    # ─────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1/4 — Web Scraping")
    logger.info("=" * 60)

    from src.scraping.scraper import scrape_multiple
    from src.utils.helpers import get_env_list

    urls = get_env_list("SCRAPE_URLS")
    if not urls:
        logger.error("No URLs configured in SCRAPE_URLS. Add them to .env.")
        sys.exit(1)

    logger.info("Scraping %d URLs...", len(urls))
    scrape_results = scrape_multiple(urls)

    successful = sum(1 for r in scrape_results if r["success"])
    logger.info("Scraping complete: %d/%d pages succeeded.", successful, len(urls))

    if successful == 0:
        logger.error("No pages were scraped successfully. Aborting.")
        sys.exit(1)

    # ─────────────────────────────────────────
    # Step 2: Text Processing & Chunking
    # ─────────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2/4 — Text Processing & Chunking")
    logger.info("=" * 60)

    from src.processing.chunker import process_all

    chunk_results = process_all()
    total_chunks = sum(r["num_chunks"] for r in chunk_results)
    logger.info("Chunking complete: %d chunks from %d sources.", total_chunks, len(chunk_results))

    # ─────────────────────────────────────────
    # Step 3: Embedding Generation
    # ─────────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 3/4 — Embedding Generation")
    logger.info("=" * 60)

    from src.embeddings.embedder import embed_and_save
    from src.utils.helpers import PROCESSED_DIR

    embeddings_path = PROCESSED_DIR / "embeddings.npy"
    embeddings = embed_and_save(embeddings_path=embeddings_path)
    logger.info("Embeddings generated: %s", embeddings.shape)

    # ─────────────────────────────────────────
    # Step 4: FAISS Index Building
    # ─────────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 4/4 — Building FAISS Index")
    logger.info("=" * 60)

    from src.indexing.vector_store import build_and_save
    from src.utils.helpers import INDEX_DIR

    index_path = INDEX_DIR / "faiss.index"
    index = build_and_save(embeddings_path=embeddings_path, index_path=index_path)
    logger.info("Index built: %d vectors.", index.ntotal)

    # ─────────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ Pipeline complete! System is ready for queries.")
    logger.info("   Run with --serve to start the API server.")
    logger.info("=" * 60)


def main() -> None:
    """Parse arguments and run the pipeline and/or API server."""
    parser = argparse.ArgumentParser(
        description="Semantic Text Similarity Search — Pipeline Runner",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the FastAPI server after running the pipeline.",
    )
    parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Start the API server without re-running the pipeline.",
    )
    args = parser.parse_args()

    if not args.serve_only:
        run_pipeline()

    if args.serve or args.serve_only:
        logger.info("Starting API server...")
        from src.api.main import start_server
        start_server()


if __name__ == "__main__":
    main()