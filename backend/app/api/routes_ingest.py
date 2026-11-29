"""Ingestion API routes — handles repository upload and indexing."""
from __future__ import annotations
import json
import os
import shutil
import threading
import time
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

from app.models.schemas import IngestGitHubRequest, IngestResponse
from app.ingestion.upload import (
    UnsafeArchiveError, clone_github_repo, save_upload, collect_files,
)
from app.ingestion.chunker import chunk_repository
from app.ingestion.graph_builder import build_code_graph, save_graph
from app.ingestion.indexer import index_chunks
from app.config import settings
from app.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/api/ingest", tags=["ingestion"])

REGISTRY_FILE = Path(settings.repos_dir) / "registry.json"
MAX_UPLOAD_BYTES = 200_000_000  # 200 MB

_registry_lock = threading.Lock()


def _load_registry() -> dict[str, dict]:
    if REGISTRY_FILE.exists():
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            log.error(f"Failed to load registry: {e}")
    return {}


def _save_registry():
    """Persist the registry atomically (write temp file, then replace)."""
    try:
        with _registry_lock:
            REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = REGISTRY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(_repo_registry, f, indent=2)
            os.replace(tmp, REGISTRY_FILE)
    except Exception as e:
        log.error(f"Failed to save registry: {e}")


# In-memory repo registry (maps repo_id → metadata)
_repo_registry: dict[str, dict] = _load_registry()


def get_repo_registry() -> dict[str, dict]:
    return _repo_registry


@router.post("/upload", response_model=IngestResponse)
async def upload_repo(file: UploadFile = File(...)):
    """Upload a ZIP file containing a code repository."""
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, "Only ZIP files are accepted")

    start = time.time()
    log.info(f"Received upload: {file.filename}")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Upload too large (max {MAX_UPLOAD_BYTES // 1_000_000} MB)")

    try:
        repo_id, repo_path = await save_upload(content, file.filename)
    except UnsafeArchiveError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("Failed to extract upload")
        raise HTTPException(400, f"Invalid ZIP archive: {e}")

    repo_name = file.filename[:-4]
    return await _process_repo(repo_id, repo_path, repo_name, start)


@router.post("/github", response_model=IngestResponse)
async def ingest_github(request: IngestGitHubRequest):
    """Clone and ingest a public GitHub repository."""
    start = time.time()
    log.info(f"Cloning GitHub repo: {request.github_url}")

    try:
        # git clone is blocking network/disk I/O — keep it off the event loop.
        repo_id, repo_path = await run_in_threadpool(clone_github_repo, request.github_url)
    except Exception as e:
        raise HTTPException(400, f"Failed to clone repository: {e}")

    repo_name = request.github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    return await _process_repo(repo_id, repo_path, repo_name, start)


@router.get("/repos")
async def list_repos():
    """List all indexed repositories."""
    return {"repos": list(_repo_registry.values())}


def _index_repo_sync(repo_id: str, repo_path: Path) -> tuple[list[Path], dict]:
    """CPU/IO heavy part of ingestion (collect → chunk → graph → index)."""
    files = collect_files(repo_path)
    if not files:
        return [], {}

    chunks = chunk_repository(repo_path, files, repo_id)
    graph = build_code_graph(chunks, repo_id)
    save_graph(graph, repo_id)
    stats = index_chunks(chunks, repo_id)
    return files, stats


def _discard_repo_files(repo_id: str, repo_path: Path) -> None:
    """Remove a repo checkout that failed to index so it doesn't pile up on disk."""
    # repo_path may be the single top-level folder inside <repos>/<repo_id>
    for candidate in (repo_path, repo_path.parent):
        try:
            if candidate.resolve().parent == settings.repos_path.resolve():
                shutil.rmtree(candidate, ignore_errors=True)
                return
        except OSError:
            pass


async def _process_repo(repo_id: str, repo_path, repo_name: str, start_time: float) -> IngestResponse:
    """Common processing pipeline for uploaded/cloned repos."""
    try:
        files, stats = await run_in_threadpool(_index_repo_sync, repo_id, repo_path)
    except Exception:
        log.exception("Ingestion failed")
        _discard_repo_files(repo_id, repo_path)
        raise HTTPException(500, "Failed to index repository")

    if not files:
        _discard_repo_files(repo_id, repo_path)
        raise HTTPException(400, "No supported source files found in repository")

    elapsed = time.time() - start_time
    log.info(f"Ingestion complete in {elapsed:.1f}s: {stats['total_chunks']} chunks")

    # Register repo
    languages = list(stats.get("languages", {}).keys())
    _repo_registry[repo_id] = {
        "repo_id": repo_id,
        "repo_name": repo_name,
        "total_files": len(files),
        "total_chunks": stats["total_chunks"],
        "languages": languages,
        "repo_path": str(repo_path),
    }
    _save_registry()

    return IngestResponse(
        repo_id=repo_id,
        repo_name=repo_name,
        total_files=len(files),
        total_chunks=stats["total_chunks"],
        languages=languages,
    )
