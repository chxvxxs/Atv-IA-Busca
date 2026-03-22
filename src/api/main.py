"""
FastAPI server for semantic text similarity search.
Provides endpoints for querying the search engine and health checking.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.search.search_engine import SearchEngine
from src.utils.helpers import get_env, get_env_int, load_env

logger = logging.getLogger(__name__)

# ─── Global search engine instance ───
_engine: SearchEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler — initialise the search engine on startup."""
    global _engine
    load_env()
    logger.info("Starting up — loading search engine...")
    try:
        _engine = SearchEngine()
        logger.info("Search engine loaded successfully.")
    except Exception as exc:
        logger.error("Failed to load search engine: %s", exc)
        _engine = None
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Semantic Search API",
    description="Search through indexed text chunks using semantic similarity.",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Request / Response Models ───

class SearchRequest(BaseModel):
    """Search query request body."""
    query: str = Field(..., min_length=1, description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")


class SearchResult(BaseModel):
    """A single search result."""
    rank: int
    text: str
    source_url: str
    title: str
    chunk_id: str
    chunk_index: int
    similarity_score: float


class SearchResponse(BaseModel):
    """Search response containing the query and ranked results."""
    query: str
    results: list[SearchResult]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    index_size: int | None = None
    model: str | None = None


# ─── Endpoints ───

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    """
    Perform a semantic similarity search.

    - **query**: The natural language text to search for.
    - **top_k**: Number of top results to return (1–50, default 5).
    """
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="Search engine is not available. Run the pipeline first.",
        )

    try:
        results = _engine.search(request.query, top_k=request.top_k)
        return SearchResponse(query=request.query, results=results)
    except Exception as exc:
        logger.error("Search failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint — reports service status and index info."""
    if _engine is None:
        return HealthResponse(status="unavailable")

    return HealthResponse(
        status="healthy",
        index_size=_engine.index.ntotal,
        model=get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )


def start_server() -> None:
    """Start the Uvicorn server programmatically."""
    import uvicorn

    load_env()
    host = get_env("API_HOST", "0.0.0.0")
    port = get_env_int("API_PORT", 8000)

    logger.info("Starting API server on %s:%d", host, port)
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    start_server()
