"""Regression tests for the hardening / bug-fix pass."""
import io
import zipfile

import networkx as nx
import pytest

from app.utils.validation import is_valid_repo_id, validate_github_url


# ── validation ────────────────────────────────────────────
@pytest.mark.parametrize("rid", ["abc12345", "repo_1", "a-b"])
def test_valid_repo_ids(rid):
    assert is_valid_repo_id(rid)


@pytest.mark.parametrize("rid", ["", "../x", "a/b", "a\\b", "x" * 65, "a b", None, 5])
def test_invalid_repo_ids(rid):
    assert not is_valid_repo_id(rid)


def test_github_url_validation():
    assert validate_github_url("https://github.com/owner/repo")
    assert validate_github_url("https://github.com/owner/repo.git")
    for bad in [
        "ext::sh -c touch /tmp/pwn", "file:///etc/passwd", "http://github.com/o/r",
        "https://evil.com/o/r", "https://github.com.evil.com/o/r",
        "https://user:pw@github.com/o/r", "-upload-pack=x", "https://github.com/o",
    ]:
        with pytest.raises(ValueError):
            validate_github_url(bad)


def test_loaders_reject_traversal_ids():
    from app.ingestion.indexer import load_bm25, load_vector_store
    from app.ingestion.graph_builder import load_graph
    assert load_bm25("../secrets") is None
    assert load_vector_store("../secrets") is None
    assert load_graph("../secrets") is None


# ── archive safety ────────────────────────────────────────
def _zip_with(entries: dict[str, bytes]) -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    buf.seek(0)
    return zipfile.ZipFile(buf)


def test_zip_path_traversal_rejected(tmp_path):
    from app.ingestion.upload import _check_zip_safety, UnsafeArchiveError
    with pytest.raises(UnsafeArchiveError):
        _check_zip_safety(_zip_with({"../evil.py": b"x"}), tmp_path)


def test_zip_bomb_rejected(tmp_path, monkeypatch):
    from app.ingestion import upload
    monkeypatch.setattr(upload, "MAX_ZIP_UNCOMPRESSED", 10)
    with pytest.raises(upload.UnsafeArchiveError):
        upload._check_zip_safety(_zip_with({"a.py": b"x" * 100}), tmp_path)


def test_zip_ok(tmp_path):
    from app.ingestion.upload import _check_zip_safety
    _check_zip_safety(_zip_with({"proj/a.py": b"x = 1"}), tmp_path)


def test_collect_files_skips_symlinks_and_uses_relative_skip_dirs(tmp_path):
    from app.ingestion.upload import collect_files
    root = tmp_path / "build" / "env" / "repo"  # ancestors named like SKIP_DIRS
    root.mkdir(parents=True)
    (root / "a.py").write_text("x = 1")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "b.py").write_text("x = 1")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    try:
        (root / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pass  # symlinks unavailable (Windows w/o privilege)
    names = {f.name for f in collect_files(root)}
    assert names == {"a.py"}


# ── retrieval ─────────────────────────────────────────────
def test_graph_expand_honours_hops(monkeypatch):
    from app.retrieval import graph_retriever as gr

    g = nx.DiGraph()
    g.add_edges_from([("f.py::a", "f.py::b"), ("f.py::b", "f.py::c")])
    monkeypatch.setattr(gr, "load_graph", lambda _id: g)

    captured = {}

    def fake_fetch(node_ids, repo_id, exclude):
        captured["ids"] = set(node_ids)
        return []

    monkeypatch.setattr(gr, "_fetch_chunks_by_graph_ids", fake_fetch)
    seed = [{"chunk_id": "1", "metadata": {"file_path": "f.py", "name": "a"}}]

    gr.graph_expand(seed, "repo", hops=1)
    assert captured["ids"] == {"f.py::b"}
    gr.graph_expand(seed, "repo", hops=2)
    assert captured["ids"] == {"f.py::b", "f.py::c"}


def _chunk(cid, path, start, content, score=0.0):
    return {
        "chunk_id": cid, "content": content, "rerank_score": score,
        "metadata": {"file_path": path, "start_line": start, "end_line": start + 1,
                     "chunk_type": "function", "name": cid},
    }


def test_context_dedupe_keeps_same_prefix_in_different_files():
    from app.retrieval.context_builder import build_context
    header = "# License header\n" * 20  # >200 identical chars
    chunks = [_chunk("a", "a.py", 1, header + "a()"), _chunk("b", "b.py", 1, header + "b()")]
    _, used = build_context(chunks)
    assert len(used) == 2


def test_context_skips_oversized_chunk_but_keeps_smaller_ones():
    from app.retrieval.context_builder import build_context
    chunks = [
        _chunk("small1", "a.py", 1, "x = 1", 3.0),
        _chunk("huge", "b.py", 1, "y" * 5000, 2.0),
        _chunk("small2", "c.py", 1, "z = 2", 1.0),
    ]
    _, used = build_context(chunks, max_tokens=100)
    assert [c["chunk_id"] for c in used] == ["small1", "small2"]


def test_context_truncates_when_first_chunk_exceeds_budget():
    from app.retrieval.context_builder import build_context
    context, used = build_context([_chunk("big", "a.py", 1, "y" * 5000)], max_tokens=100)
    assert len(used) == 1 and "[truncated]" in context


def test_bm25_hit_fuses_with_vector_metadata():
    from app.retrieval.hybrid_retriever import _reciprocal_rank_fusion
    bm25 = [{"chunk_id": "c", "metadata": {"name": "m"}, "content": "x"}]
    vec = [{"chunk_id": "c", "metadata": {"name": "m", "parent_class": "K"}, "content": "x"}]
    fused = _reciprocal_rank_fusion(bm25, vec)
    assert fused["c"]["metadata"]["parent_class"] == "K"


def test_unindexed_repo_raises(monkeypatch):
    from app.retrieval import hybrid_retriever as hr
    monkeypatch.setattr(hr, "load_vector_store", lambda _i: None)
    monkeypatch.setattr(hr, "load_bm25", lambda _i: None)
    with pytest.raises(hr.RepoNotIndexedError):
        hr.hybrid_retrieve("q", "nope1234")


# ── query analysis / memory ───────────────────────────────
def test_intent_uses_whole_words():
    from app.retrieval.query_analyzer import classify_intent
    assert classify_intent("what is the prefix") == "general"  # not "fix"
    assert classify_intent("fix the bug") == "debug"


def test_conversation_store_is_bounded(monkeypatch):
    from app.generation import memory
    monkeypatch.setattr(memory, "MAX_CONVERSATIONS", 3)
    memory._conversations.clear()
    for i in range(10):
        memory.get_or_create_conversation(f"c{i}")
    assert len(memory._conversations) == 3
    conv = memory.get_or_create_conversation("c9")
    for _ in range(100):
        conv.add_turn("user", "hi")
    assert len(conv.turns) <= memory.MAX_TURNS_PER_CONVERSATION


# ── API ───────────────────────────────────────────────────
def test_ws_malformed_json_keeps_connection_open():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app).websocket_connect("/api/query/stream") as ws:
        ws.send_text("not json")
        assert ws.receive_json()["error_code"] == "bad_request"
        ws.send_json({"repo_id": "../etc", "question": "q"})
        assert ws.receive_json()["error_code"] == "bad_request"


def test_http_unindexed_repo_is_404():
    from fastapi.testclient import TestClient
    from app.main import app
    res = TestClient(app).post("/api/query/", json={"repo_id": "doesnotexist", "question": "hi"})
    assert res.status_code == 404
    assert res.json()["detail"]["error_code"] == "repo_not_found"


def test_http_rejects_bad_repo_id_and_github_url():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    assert c.post("/api/query/", json={"repo_id": "../x", "question": "hi"}).status_code == 422
    assert c.post("/api/ingest/github", json={"github_url": "ext::sh -c id"}).status_code == 422
