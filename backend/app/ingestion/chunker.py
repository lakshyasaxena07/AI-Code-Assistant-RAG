"""AST-aware chunking engine.

Converts parsed AST structures into CodeChunk objects. Key design decisions:
- Functions and methods become individual chunks (primary retrieval unit)
- Classes get a summary chunk (signature + docstring + method list)
- Each file gets a module-level summary chunk (imports + structure overview)
- Large functions that exceed max_chunk_tokens are split at logical boundaries
- Non-parseable files (markdown, config) become single whole-file chunks
"""
from __future__ import annotations
from pathlib import Path

from app.config import settings
from app.models.chunk import CodeChunk
from app.ingestion.parser import parse_file_ast
from app.ingestion.upload import detect_language
from app.utils.logger import get_logger

log = get_logger(__name__)


def chunk_file(file_path: Path, repo_root: Path, repo_id: str) -> list[CodeChunk]:
    """Chunk a single source file into CodeChunk objects."""
    try:
        source_code = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        log.warning(f"Cannot read {file_path}: {e}")
        return []

    if not source_code.strip():
        return []

    relative_path = str(file_path.relative_to(repo_root)).replace("\\", "/")
    language = detect_language(file_path)
    chunks: list[CodeChunk] = []

    # Parse AST if language is supported
    if language:
        parsed = parse_file_ast(file_path, source_code, language)
        # Extract function chunks
        for fn in parsed["functions"]:
            chunks.append(_make_chunk(fn, relative_path, language, repo_id))

        # Extract class chunks (summary + individual methods)
        for cls in parsed["classes"]:
            # Class summary chunk
            summary_content = _build_class_summary(cls)
            chunks.append(CodeChunk(
                content=summary_content,
                file_path=relative_path,
                language=language,
                chunk_type="class",
                name=cls["name"],
                start_line=cls["start_line"],
                end_line=cls["end_line"],
                docstring=cls.get("docstring"),
                signature=cls.get("signature"),
                calls=cls.get("calls", []),
                repo_id=repo_id,
            ))
            # Individual method chunks
            for method in cls.get("methods", []):
                chunks.append(_make_chunk(method, relative_path, language, repo_id))

        # Module summary chunk — always created for files with parsed content
        chunks.append(_build_module_summary(
            relative_path, language, source_code, parsed, repo_id
        ))
        
        # No functions/classes found (unsupported language, syntax error, or
        # script-style file): index the whole file as overlapping windows.
        if len(chunks) <= 1:
            chunks.extend(_window_chunks(
                source_code, relative_path, language, file_path.name, repo_id,
                chunk_type="code_block",
            ))
    else:
        # Non-code file (markdown, config, ...): windowed so nothing is truncated.
        chunks.extend(_window_chunks(
            source_code, relative_path, file_path.suffix.lstrip("."),
            file_path.name, repo_id, chunk_type="file",
        ))

    return chunks


def _window_chunks(
    source_code: str,
    file_path: str,
    language: str,
    base_name: str,
    repo_id: str,
    chunk_type: str,
    overlap_lines: int = 8,
) -> list[CodeChunk]:
    """Split source into overlapping line windows of ~max_chunk_tokens tokens.

    Uses ~4 chars/token. Windows break on line boundaries so line numbers in
    citations stay accurate. Name is ``<file>#<n>`` (unique per file) for graph ids.
    """
    char_budget = settings.max_chunk_tokens * 4
    lines = source_code.splitlines()
    windows: list[tuple[int, int]] = []  # (start_idx, end_idx_exclusive)
    i = 0
    while i < len(lines):
        size = 0
        j = i
        while j < len(lines) and (size + len(lines[j]) + 1 <= char_budget or j == i):
            size += len(lines[j]) + 1
            j += 1
        windows.append((i, j))
        if j >= len(lines):
            break
        i = max(j - overlap_lines, i + 1)

    chunks = []
    for n, (a, b) in enumerate(windows):
        text = "\n".join(lines[a:b])
        if not text.strip():
            continue
        chunks.append(CodeChunk(
            content=text,
            file_path=file_path,
            language=language,
            chunk_type=chunk_type,
            name=base_name if len(windows) == 1 else f"{base_name}#{n + 1}",
            start_line=a + 1,
            end_line=b,
            repo_id=repo_id,
        ))
    return chunks


def chunk_repository(repo_path: Path, files: list[Path], repo_id: str) -> list[CodeChunk]:
    """Chunk all files in a repository."""
    all_chunks = []
    for f in files:
        file_chunks = chunk_file(f, repo_path, repo_id)
        all_chunks.extend(file_chunks)
    log.info(f"Generated {len(all_chunks)} chunks from {len(files)} files")
    return all_chunks


def _make_chunk(fn_info: dict, file_path: str, language: str, repo_id: str) -> CodeChunk:
    """Create a CodeChunk from a parsed function/method dict."""
    return CodeChunk(
        content=fn_info["content"],
        file_path=file_path,
        language=language,
        chunk_type="method" if fn_info.get("parent_class") else "function",
        name=fn_info["name"],
        start_line=fn_info["start_line"],
        end_line=fn_info["end_line"],
        docstring=fn_info.get("docstring"),
        signature=fn_info.get("signature"),
        calls=fn_info.get("calls", []),
        parent_class=fn_info.get("parent_class"),
        repo_id=repo_id,
    )


def _build_class_summary(cls: dict) -> str:
    """Build a concise class summary: signature + docstring + method signatures."""
    lines = [cls.get("signature", f"class {cls['name']}")]
    if cls.get("docstring"):
        lines.append(f'    """{cls["docstring"]}"""')
    for m in cls.get("methods", []):
        sig = m.get("signature", f"    def {m['name']}(...)")
        lines.append(f"    {sig}")
        if m.get("docstring"):
            lines.append(f'        """{m["docstring"]}"""')
    return "\n".join(lines)


def _build_module_summary(
    file_path: str,
    language: str,
    source_code: str,
    parsed: dict,
    repo_id: str,
) -> CodeChunk:
    """Build a module-level summary chunk capturing file structure."""
    lines = [f"# Module: {file_path}"]
    if parsed.get("module_docstring"):
        lines.append(f"# {parsed['module_docstring']}")
    if parsed["imports"]:
        lines.append("\n# Imports:")
        for imp in parsed["imports"][:15]:
            lines.append(imp)
    if parsed["classes"]:
        lines.append("\n# Classes:")
        for cls in parsed["classes"]:
            lines.append(f"#   - {cls['name']} ({len(cls.get('methods', []))} methods)")
    if parsed["functions"]:
        lines.append("\n# Functions:")
        for fn in parsed["functions"]:
            sig = fn.get("signature", fn["name"])
            lines.append(f"#   - {sig}")

    return CodeChunk(
        content="\n".join(lines),
        file_path=file_path,
        language=language,
        chunk_type="module_summary",
        name=file_path.split("/")[-1],
        start_line=1,
        end_line=source_code.count("\n") + 1,
        docstring=parsed.get("module_docstring"),
        imports=[_extract_import_name(i) for i in parsed["imports"]],
        repo_id=repo_id,
    )


def _extract_import_name(import_stmt: str) -> str:
    """Extract the module name from an import statement."""
    parts = import_stmt.replace("from ", "").replace("import ", "").split()
    return parts[0] if parts else import_stmt
