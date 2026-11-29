"""Regression tests for chunking, context building and LLM error propagation."""
import asyncio
from pathlib import Path

import pytest

from app.ingestion.chunker import chunk_file
from app.ingestion.graph_builder import build_code_graph
from app.retrieval.context_builder import build_context

PY_SRC = '''"""Mod doc."""
import os
from a.b import c


def helper(x):
    """Help."""
    return os.path.join(x)


@decorator
class Svc:
    """Service."""

    def run(self):
        return helper(1)

    async def stop(self):
        pass
'''


def _chunks(tmp_path: Path, name: str, text: str):
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return chunk_file(f, tmp_path, "r1")


def test_python_ast_chunks(tmp_path):
    chunks = _chunks(tmp_path, "m.py", PY_SRC)
    by_name = {(c.chunk_type, c.name): c for c in chunks}
    assert ("function", "helper") in by_name
    assert ("class", "Svc") in by_name
    assert ("method", "run") in by_name and ("method", "stop") in by_name
    assert by_name[("method", "run")].parent_class == "Svc"
    assert "helper" in by_name[("method", "run")].calls
    assert by_name[("function", "helper")].docstring == "Help."


def test_call_edges_in_graph(tmp_path):
    g = build_code_graph(_chunks(tmp_path, "m.py", PY_SRC), "r1")
    assert g.has_edge("m.py::Svc.run", "m.py::helper")
    assert g.edges["m.py::Svc.run", "m.py::helper"]["relation"] == "calls"


def test_syntax_error_falls_back_to_windows(tmp_path):
    chunks = _chunks(tmp_path, "bad.py", "def broken(:\n    pass\n" * 3)
    assert any(c.chunk_type == "code_block" for c in chunks)


def test_large_file_not_truncated(tmp_path):
    text = "\n".join(f"line_{i} = {i}" for i in range(2000))
    chunks = [c for c in _chunks(tmp_path, "big.txt", text) if c.chunk_type == "file"]
    assert len(chunks) > 1
    assert chunks[-1].end_line == 2000
    assert len({c.name for c in chunks}) == len(chunks)  # unique graph ids
    assert "line_1999 = 1999" in chunks[-1].content


def _chunk(cid, **kw):
    return {"chunk_id": cid, "content": f"content {cid}", "metadata": {"file_path": f"{cid}.py"}, **kw}


def test_context_keeps_negative_rerank_scores():
    """bge-reranker logits are often < -1; those chunks must not be dropped."""
    chunks = [
        _chunk("a", rerank_score=-3.0),
        _chunk("b", rerank_score=2.0),
        _chunk("n", source="graph_expansion", rerank_score=-1.0),
    ]
    _, used = build_context(chunks)
    assert [c["chunk_id"] for c in used] == ["b", "a", "n"]


def test_context_without_reranker_uses_rrf():
    chunks = [_chunk("a", rrf_score=0.1), _chunk("b", rrf_score=0.9)]
    _, used = build_context(chunks)
    assert [c["chunk_id"] for c in used] == ["b", "a"]


def test_anthropic_receives_history(monkeypatch):
    import sys, types
    from app.generation import llm_client

    seen = {}

    class FakeMessages:
        async def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")])

    class FakeClient:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(AsyncAnthropic=FakeClient))
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    out = asyncio.run(llm_client._anthropic_generate("q2", history))
    assert out == "ok"
    assert [m["content"] for m in seen["messages"]] == ["q1", "a1", "q2"]
