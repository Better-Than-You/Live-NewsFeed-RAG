"""FastAPI app exposing the RAG pipeline: GET /health, POST /ask, and a root page."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from newsrag.ask import ask
from newsrag.config import get_settings
from newsrag.config import Settings
from newsrag.index.store import get_collection
from newsrag.retrieve.rerank import get_cross_encoder
from newsrag.retrieve.search import get_bm25_index

# Optional chat page; served at GET / when present
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class AskRequest(BaseModel):
    """Body of POST /ask: the question plus optional retrieval filters."""

    question: str = Field(min_length=1, max_length=500)
    source: str | None = None  # feed domain, e.g. "www.cbc.ca"
    days: int | None = Field(None, ge=1, le=365)  # only articles from the last N days
    k: int | None = Field(None, ge=1, le=20)  # number of chunks to retrieve


class SourceOut(BaseModel):
    """One numbered citation returned with an answer."""

    index: int
    title: str
    url: str
    source: str
    published: str


class AskResponse(BaseModel):
    """Answer text, the mode it was produced in, and its cited sources."""

    answer: str
    mode: str  # "llm", "extractive" or "none"
    sources: list[SourceOut]
    model: str = ""  # LLM model that produced the answer; "" for extractive/none
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


@lru_cache(maxsize=1)
def get_collection_cached() -> Any:
    """Open the Chroma collection once per process, using current settings."""
    settings = get_settings()
    return get_collection(settings.chroma_path, settings.collection, model_name=settings.embed_model)


def collection_dep() -> Any:
    """FastAPI dependency returning the collection; override in tests via dependency_overrides."""
    return get_collection_cached()


def warm_up(collection: Any, settings: Settings) -> None:
    """Build the BM25 index and load the reranker now, so the first query is not slow."""
    if collection.count() == 0 or settings.retriever == "vector":
        return
    get_bm25_index(collection)
    if settings.retriever == "hybrid_rerank":
        get_cross_encoder()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm the retrieval caches at startup; a failure only costs speed, never startup."""
    try:
        warm_up(get_collection_cached(), get_settings())
    except Exception as exc:  # noqa: BLE001
        print(f"warm-up skipped: {exc}")
    yield


app = FastAPI(title="Live News RAG", lifespan=lifespan)


@app.get("/health")
def health(collection: Any = Depends(collection_dep)) -> dict[str, Any]:
    """Report service status and the number of indexed chunks."""
    return {"status": "ok", "chunks": collection.count()}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest, collection: Any = Depends(collection_dep)) -> AskResponse:
    """Answer a question from the indexed news, with numbered sources."""
    result = ask(
        req.question,
        collection=collection,
        source=req.source,
        days=req.days,
        k=req.k,
    )
    return AskResponse(
        answer=result.text,
        mode=result.mode,
        model=result.model,
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
        sources=[
            SourceOut(
                index=s.index,
                title=s.title,
                url=s.url,
                source=s.source,
                published=s.published,
            )
            for s in result.sources
        ],
    )


@app.get("/")
def root() -> Response:
    """Serve the chat page if it exists, otherwise a small service pointer."""
    if STATIC_INDEX.is_file():
        return FileResponse(STATIC_INDEX, media_type="text/html")
    return JSONResponse({"service": "Live News RAG", "docs": "/docs"})
