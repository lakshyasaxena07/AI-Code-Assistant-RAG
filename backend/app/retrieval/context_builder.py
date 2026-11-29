"""Context builder — assembles the final context window for the LLM.

Takes reranked + graph-expanded chunks and constructs a coherent,
deduplicated context string that fits within the token budget.
Prioritizes by rerank score, deduplicates overlapping code, and
formats each chunk with file/line metadata for citation.
"""
from __future__ import annotations

from app.config import settings
from app.utils.logger import get_logger

log = get_logger(__name__)


def build_context(
    chunks: list[dict],
    max_tokens: int | None = None,
) -> tuple[str, list[dict]]:
    """Assemble the context window from retrieved chunks.

    Returns:
        Tuple of (formatted context string, list of chunks actually used).
    """
    max_tokens = max_tokens or settings.max_context_tokens

    # Primary results first, ranked by rerank score (raw cross-encoder logits can be
    # negative, so never use a score threshold), falling back to the RRF score when
    # the reranker was bypassed. Graph-expanded neighbours come after.
    expanded = [c for c in chunks if c.get("source") == "graph_expansion"]
    primary = [c for c in chunks if c.get("source") != "graph_expansion"]
    primary.sort(
        key=lambda x: x.get("rerank_score", x.get("rrf_score", 0.0)),
        reverse=True,
    )

    ordered = primary + expanded

    # Deduplicate identical chunks. The key includes location, so two different
    # files that merely start with the same 200 chars (license header, imports)
    # are no longer collapsed into one.
    seen_content = set()
    unique = []
    for c in ordered:
        meta = c.get("metadata", {})
        content_key = (
            meta.get("file_path", ""), meta.get("start_line"), meta.get("end_line"),
            c.get("content", ""),
        )
        if content_key not in seen_content:
            seen_content.add(content_key)
            unique.append(c)

    # Build context within token budget (rough: 1 token ≈ 4 chars)
    context_parts = []
    used_chunks = []
    current_chars = 0
    char_limit = max_tokens * 4

    for chunk in unique:
        meta = chunk.get("metadata", {})
        file_path = meta.get("file_path", "unknown")
        start_line = meta.get("start_line", "?")
        end_line = meta.get("end_line", "?")
        chunk_type = meta.get("chunk_type", "code")
        name = meta.get("name", "")
        content = chunk.get("content", "")

        # Format with citation markers
        header = f"--- [{file_path}:{start_line}-{end_line}] ({chunk_type}: {name}) ---"
        section = f"{header}\n{content}\n"

        remaining = char_limit - current_chars
        if len(section) > remaining:
            # Nothing fit yet (first chunk larger than the whole budget): truncate it
            # rather than send the LLM an empty context. Otherwise skip this chunk
            # and keep trying smaller ones instead of stopping at the first overflow.
            if not used_chunks and remaining > len(header) + 80:
                body = content[: remaining - len(header) - 40]
                section = f"{header}\n{body}\n... [truncated]\n"
            else:
                continue

        context_parts.append(section)
        used_chunks.append(chunk)
        current_chars += len(section)

    context = "\n".join(context_parts)

    log.info(
        f"[TIMING] Context built: {len(used_chunks)} chunks, "
        f"~{current_chars // 4} tokens"
    )

    return context, used_chunks
