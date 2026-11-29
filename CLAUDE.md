# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout

The git repo root is `AI-Code-Assistant-RAG/` (nested inside the `AI-Code-Assitant-RAG` working folder). It has two independent Python apps: a FastAPI backend (`backend/`) and a Streamlit frontend (`frontend/app.py`). `frontend/CLAUDE.md` and `frontend/AGENTS.md` contain leftover Next.js boilerplate that does not apply, because the frontend is Streamlit.

## Commands

Backend (run from `backend/`, since settings and `./data/...` paths are relative to it):
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload   # docs at /docs
python -m pytest tests/                                     # all tests
python -m pytest tests/test_llm_gemini.py::test_default_gemini_configuration   # single test
```
Install `pytest` with `pip install -r requirements-dev.txt`. Tests live in `tests/` (LLM provider tests mock the provider; `test_hardening.py` covers validation, archive safety, retrieval and API behaviour). `torch` and `sentence_transformers` are imported lazily, so tests don't need them.

Frontend (from `frontend/`): `pip install -r requirements.txt && streamlit run app.py --server.port=8501`. It reads `BACKEND_URL` and `WS_URL` (default `ws://localhost:8000`) from the environment.

Docker (the Hugging Face Spaces target): `docker build -t ai-code-assistant . && docker run -p 7860:7860 --env-file backend/.env ai-code-assistant`. `start.sh` runs uvicorn on port 8000 in the background, then Streamlit on port 7860.

Config: copy `backend/.env.example` to `backend/.env`. Settings live in `backend/app/config.py` (pydantic-settings). The default provider is `gemini` with model `gemini-1.5-flash`. `llm_client.py` supports gemini, groq, openai and anthropic. `CORS_ORIGINS` is a JSON-array string. `backend/data/` (chroma, repos, graphs, `registry.json`) is git-ignored. The README's examples differ from the code defaults (it shows groq).

## Architecture

**Ingestion** (`api/routes_ingest.py::_process_repo`, shared by ZIP upload and GitHub clone):
`ingestion/upload.py` (`collect_files`) → `chunker.py` (`chunk_repository`; intended to be AST-aware via `parser.py`, but tree-sitter is commented out of `requirements.txt`, so the parser currently always takes its empty fallback path) → `graph_builder.py` (code relationship graph saved per repo under `graph_dir`) → `indexer.py` (embeddings from `embedder.py` pickled to `<chroma_persist_dir>/<repo_id>_vectors.pkl` and searched with in-memory torch cosine similarity, plus a pickled BM25 index in `graph_dir`). ChromaDB is not used, despite the setting names and the README. The repo registry is a module-level dict persisted to `repos_dir/registry.json`. `routes_repo.py` and other modules read it through `get_repo_registry()`.

**Query pipeline** (`api/routes_query.py`). The retrieval half lives once in `_retrieve_context` (run in a threadpool) and is shared by `_execute_pipeline` (`POST /api/query/`) and the `/api/query/stream` WebSocket handler; only the generation step differs. Querying an unindexed repo raises `RepoNotIndexedError` (HTTP 404 / WS `repo_not_found`). `repo_id` values are validated (`utils/validation.py`) because they are used in index file names.
1. `query_analyzer`: `classify_intent` → `get_intent_config` (per-intent `top_k_multiplier` and `graph_hops`) → `rewrite_query` (uses conversation context summary)
2. `hybrid_retriever.hybrid_retrieve` (BM25 + vector, fused with RRF; `hybrid_alpha` setting)
3. `reranker.rerank` (cross-encoder, `bge-reranker-base`)
4. `graph_retriever.graph_expand` (adds neighbouring chunks from the code graph)
5. `context_builder.build_context` (fits chunks to `max_context_tokens`)
6. `generation/llm_client` (blocking or async-streaming) with `prompts.py` and conversation history from `memory.py`
7. `generation/guard.verify_response` checks the answer against the used chunks

The WebSocket protocol sends `retrieval_info`, then `token` messages, then `done` (with `conversation_id` and `verification`), or `error`. Conversation memory is in-process (`memory.get_or_create_conversation`), so it is lost on restart.

`models/schemas.py` holds the API Pydantic models. `models/chunk.py` holds the chunk model shared by ingestion and retrieval. Chunk metadata (`file_path`, `name`, `chunk_type`, `start_line`, `end_line`, `language`) is read by the retrieval info builder, so keep those keys stable.

## Conventions and workflow rules

- **Keep indexing and querying decoupled.** Ingestion (`app/ingestion/`, `api/routes_ingest.py`) and the query pipeline (`app/retrieval/`, `app/generation/`, `api/routes_query.py`) share only the stored index, the code graph and chunk metadata.
- **Preserve code boundaries.** Don't replace the AST/structure-aware chunking in `chunker.py` and `parser.py` with naive character splitting. The line-based chunker is only the fallback. Chunk size parameters (`max_chunk_tokens`, `min_chunk_tokens`) and retrieval parameters belong in `app/config.py`, not hardcoded.
- **Embedding model consistency.** The embedding model used at query time must be the one used at indexing time (`embedding_model` in `config.py`).
- **Warn before index-breaking changes.** Before changing chunking logic or the embedding model, tell the user that existing indexes (`data/chroma/*.pkl`, BM25 pickles and graphs) must be rebuilt by re-ingesting repos.
- **Check retrieval after changes.** After modifying the retriever, reranker or prompt templates, run a sample query against an indexed repo to check retrieval quality.
- **Secrets.** Keys come from `backend/.env` through `settings` in `config.py`. Never hardcode them, and never commit `.env` or `backend/data/` (both are git-ignored).
