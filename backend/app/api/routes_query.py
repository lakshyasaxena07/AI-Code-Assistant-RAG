"""Query API routes — handles chat queries with the full RAG pipeline."""
from __future__ import annotations
import json
import time

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from app.models.schemas import QueryRequest, QueryResponse, RetrievalInfo, RetrievedChunk
from app.retrieval.query_analyzer import classify_intent, rewrite_query, get_intent_config
from app.config import settings
from app.retrieval.hybrid_retriever import hybrid_retrieve, RepoNotIndexedError
from app.retrieval.reranker import rerank
from app.retrieval.graph_retriever import graph_expand
from app.retrieval.context_builder import build_context
from app.generation.llm_client import (
    LLMError, generate_response, generate_response_stream, sanitize_error_message,
)
from app.generation.memory import get_or_create_conversation
from app.generation.guard import verify_response
from app.utils.logger import get_logger
from app.utils.validation import is_valid_repo_id

MAX_QUESTION_CHARS = 4000

log = get_logger(__name__)
router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Full RAG query pipeline — non-streaming."""
    try:
        result = await _execute_pipeline(
            repo_id=request.repo_id,
            question=request.question,
            conversation_id=request.conversation_id,
        )
        return result
    except RepoNotIndexedError as e:
        raise HTTPException(404, detail={"error_code": "repo_not_found", "message": str(e)})
    except LLMError as e:
        status_code = e.status_code or 500
        if e.error_code == "auth_error":
            status_code = 401
        elif e.error_code in ("quota_exhausted", "rate_limit"):
            status_code = 429
        elif e.error_code == "service_unavailable":
            status_code = 503
        elif e.error_code == "timeout":
            status_code = 504
        headers = {}
        if e.retry_after:
            headers["Retry-After"] = str(int(e.retry_after))
        raise HTTPException(
            status_code=status_code,
            detail={"error_code": e.error_code, "message": e.message},
            headers=headers if headers else None,
        )


@router.websocket("/stream")
async def query_stream(websocket: WebSocket):
    """WebSocket endpoint for streaming responses.

    Client sends: {"repo_id": "...", "question": "...", "conversation_id": "..."}
    Server streams: {"type": "token", "data": "..."} for each token
                    {"type": "retrieval_info", "data": {...}} with retrieval metadata
                    {"type": "done", "data": {...}} when complete
                    {"type": "error", "data": "...", "error_code": "...", "retry_after": float|null}
    A failed request sends an error message but keeps the socket open.
    """
    await websocket.accept()
    try:
        while True:
            try:
                request = json.loads(await websocket.receive_text())
                if not isinstance(request, dict):
                    raise ValueError("request must be a JSON object")
            except (ValueError, TypeError):
                # Malformed input used to kill the whole connection.
                await websocket.send_json({
                    "type": "error", "data": "Invalid request: expected a JSON object",
                    "error_code": "bad_request", "retry_after": None,
                })
                continue
            try:
                await _handle_stream_request(websocket, request)
            except WebSocketDisconnect:
                raise
            except RepoNotIndexedError as e:
                await websocket.send_json({
                    "type": "error", "data": str(e),
                    "error_code": "repo_not_found", "retry_after": None,
                })
            except LLMError as e:
                log.error(f"LLM error [{e.error_code}]: {e.message}")
                await websocket.send_json({
                    "type": "error",
                    "data": e.message,
                    "error_code": e.error_code,
                    "status_code": e.status_code,
                    "retry_after": e.retry_after,
                })
            except Exception as e:
                log.exception("Query failed")
                await websocket.send_json({
                    "type": "error",
                    "data": sanitize_error_message(str(e)) or "Internal error",
                    "error_code": "internal_error",
                    "retry_after": None,
                })
    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
    except Exception as e:
        log.error(f"WebSocket error: {e}")


def _retrieve_context(repo_id: str, question: str, conversation) -> dict:
    """Shared retrieval half of the pipeline (intent → rewrite → retrieve → rerank
    → graph expand → context). Blocking/CPU-bound: call it via run_in_threadpool.

    Used by both the HTTP and the WebSocket endpoint so they cannot drift apart.
    """
    start = time.time()
    context_summary = conversation.get_context_summary()
    history = conversation.get_history()

    intent = classify_intent(question)
    intent_config = get_intent_config(intent)
    rewritten = rewrite_query(question, intent, context_summary)

    top_k = max(1, int(settings.retrieval_top_k * intent_config["top_k_multiplier"]))
    candidates = hybrid_retrieve(rewritten, repo_id, top_k=top_k)
    reranked = rerank(question, candidates)
    expanded = graph_expand(reranked, repo_id, hops=intent_config["graph_hops"])
    context, used_chunks = build_context(expanded)

    retrieval_ms = (time.time() - start) * 1000
    retrieval_info = _build_retrieval_info(
        question, rewritten, intent,
        sum(1 for c in candidates if c.get("bm25_rank", -1) >= 0),
        sum(1 for c in candidates if c.get("vector_rank", -1) >= 0),
        len(reranked), retrieval_ms, used_chunks,
    )
    return {
        "intent": intent,
        "history": history,
        "context": context,
        "used_chunks": used_chunks,
        "retrieval_info": retrieval_info,
    }


def _record_turn(conversation, question: str, answer: str, used_chunks: list[dict]) -> None:
    referenced_files = sorted({
        c.get("metadata", {}).get("file_path", "") for c in used_chunks
    } - {""})
    conversation.add_turn("user", question)
    conversation.add_turn("assistant", answer[:500], referenced_files)


async def _handle_stream_request(websocket: WebSocket, request: dict) -> None:
    repo_id = request.get("repo_id", "")
    question = request.get("question", "")
    conversation_id = request.get("conversation_id")

    if not isinstance(question, str) or not question.strip() or not is_valid_repo_id(repo_id):
        await websocket.send_json({
            "type": "error", "data": "Missing or invalid repo_id or question",
            "error_code": "bad_request", "retry_after": None,
        })
        return
    if len(question) > MAX_QUESTION_CHARS:
        await websocket.send_json({
            "type": "error", "data": f"Question too long (max {MAX_QUESTION_CHARS} characters)",
            "error_code": "bad_request", "retry_after": None,
        })
        return
    if conversation_id is not None and not (isinstance(conversation_id, str) and len(conversation_id) <= 64):
        conversation_id = None

    conversation = get_or_create_conversation(conversation_id)
    # Retrieval is blocking (embedding, BM25, cross-encoder): keep it off the event loop.
    r = await run_in_threadpool(_retrieve_context, repo_id, question, conversation)

    await websocket.send_json({
        "type": "retrieval_info",
        "data": r["retrieval_info"].model_dump(),
    })

    parts: list[str] = []
    async for token in generate_response_stream(question, r["context"], r["intent"], r["history"]):
        parts.append(token)
        await websocket.send_json({"type": "token", "data": token})
    full_response = "".join(parts)

    verification = verify_response(full_response, r["used_chunks"])
    _record_turn(conversation, question, full_response, r["used_chunks"])

    await websocket.send_json({
        "type": "done",
        "data": {
            "conversation_id": conversation.conversation_id,
            "verification": verification,
        },
    })


async def _execute_pipeline(
    repo_id: str,
    question: str,
    conversation_id: str | None = None,
) -> QueryResponse:
    """Execute the full RAG pipeline (non-streaming)."""
    conversation = get_or_create_conversation(conversation_id)
    r = await run_in_threadpool(_retrieve_context, repo_id, question, conversation)

    answer = await generate_response(question, r["context"], r["intent"], r["history"])

    verify_response(answer, r["used_chunks"])
    _record_turn(conversation, question, answer, r["used_chunks"])

    return QueryResponse(
        answer=answer,
        retrieval_info=r["retrieval_info"],
        conversation_id=conversation.conversation_id,
    )


def _build_retrieval_info(
    original: str, rewritten: str, intent: str,
    bm25_count: int, vector_count: int, reranked_count: int,
    latency_ms: float, used_chunks: list[dict],
) -> RetrievalInfo:
    chunks = []
    for c in used_chunks:
        meta = c.get("metadata", {})
        chunks.append(RetrievedChunk(
            chunk_id=c.get("chunk_id", ""),
            file_path=meta.get("file_path", ""),
            name=meta.get("name", ""),
            chunk_type=meta.get("chunk_type", ""),
            start_line=meta.get("start_line", 0) if isinstance(meta.get("start_line"), int) else 0,
            end_line=meta.get("end_line", 0) if isinstance(meta.get("end_line"), int) else 0,
            content=c.get("content", "")[:500],  # Truncate for API response
            score=round(c.get("rerank_score", c.get("rrf_score", 0)), 4),
            language=meta.get("language", ""),
        ))

    return RetrievalInfo(
        original_query=original,
        rewritten_query=rewritten,
        intent=intent,
        bm25_count=bm25_count,
        vector_count=vector_count,
        reranked_count=reranked_count,
        latency_ms=round(latency_ms, 1),
        retrieved_chunks=chunks,
    )
