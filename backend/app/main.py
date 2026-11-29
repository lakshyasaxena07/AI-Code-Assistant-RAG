"""FastAPI application entry point."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.routes_ingest import router as ingest_router
from app.api.routes_query import router as query_router
from app.api.routes_repo import router as repo_router
from app.utils.logger import get_logger

log = get_logger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the embedding model so the first query has no cold-start delay."""
    try:
        from app.ingestion.embedder import get_embedding_model
        log.info("Preloading embedding model on startup...")
        await asyncio.to_thread(get_embedding_model)
        log.info("Embedding model preloaded successfully.")
    except Exception as e:
        log.warning(f"Model startup preload deferred: {e}")
    yield


app = FastAPI(
    title="AI Codebase Intelligence Assistant",
    description="Advanced RAG-powered code analysis, debugging, and architecture reasoning engine",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(ingest_router)
app.include_router(query_router)
app.include_router(repo_router)


@app.get("/")
async def root():
    return {
        "name": "AI Codebase Intelligence Assistant",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        reload_dirs=["app"],
        reload_excludes=["data/*", "*/data/*"],
    )
