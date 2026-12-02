"""Retrieval ablation for the paper. Run from backend/ after (re-)ingesting the target repo.

    python -m eval.run_eval --repo-id <id> [--queries eval/queries.jsonl] [--out eval/results.json]

Relevance is file-level: a chunk is relevant if its file_path is in the query's `relevant` list.
Modes (each reuses the production functions, no reimplementation):
  bm25 | vector | hybrid | hybrid_rerank | hybrid_rerank_graph | full
`full` = production path (intent -> rewrite -> hybrid -> rerank -> graph -> context).
"""
from __future__ import annotations
import argparse, json, statistics, time
from pathlib import Path

from app.config import settings
from app.retrieval.hybrid_retriever import hybrid_retrieve, _bm25_search, _vector_search
from app.retrieval.reranker import rerank
from app.retrieval.graph_retriever import graph_expand
from app.retrieval.context_builder import build_context
from app.retrieval.query_analyzer import classify_intent, get_intent_config, rewrite_query

KS = (1, 3, 5)


def run_mode(mode: str, q: str, repo_id: str):
    """Return (ranked chunks, used-in-context chunks)."""
    k = settings.retrieval_top_k
    if mode == "bm25":
        r = _bm25_search(q, repo_id, k)
    elif mode == "vector":
        r = _vector_search(q, repo_id, k)
    elif mode == "hybrid":
        r = hybrid_retrieve(q, repo_id, top_k=k)
    elif mode == "hybrid_rerank":
        r = rerank(q, hybrid_retrieve(q, repo_id, top_k=k))
    elif mode == "hybrid_rerank_graph":
        r = graph_expand(rerank(q, hybrid_retrieve(q, repo_id, top_k=k)), repo_id,
                         hops=settings.graph_expansion_hops)
    elif mode == "full":
        intent = classify_intent(q)
        cfg = get_intent_config(intent)
        rq = rewrite_query(q, intent, "")
        top_k = max(1, int(k * cfg["top_k_multiplier"]))
        r = graph_expand(rerank(q, hybrid_retrieve(rq, repo_id, top_k=top_k)), repo_id,
                         hops=cfg["graph_hops"])
    else:
        raise ValueError(mode)
    _, used = build_context(r)
    return r, used


def files(chunks):
    return [c.get("metadata", {}).get("file_path", "") for c in chunks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--queries", default="eval/queries.jsonl")
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--warmup", type=int, default=2, help="untimed queries to load models")
    a = ap.parse_args()

    qs = [json.loads(l) for l in Path(a.queries).read_text(encoding="utf-8").splitlines() if l.strip()]
    modes = ["bm25", "vector", "hybrid", "hybrid_rerank", "hybrid_rerank_graph", "full"]
    for q in qs[: a.warmup]:
        run_mode("hybrid_rerank", q["query"], a.repo_id)

    results = {}
    for m in modes:
        hits = {k: 0 for k in KS}
        rr, ctx_hit, lat = [], 0, []
        per_query = []
        for q in qs:
            rel = set(q["relevant"])
            t0 = time.perf_counter()
            ranked, used = run_mode(m, q["query"], a.repo_id)
            lat.append((time.perf_counter() - t0) * 1000)
            fl = files(ranked)
            first = next((i + 1 for i, f in enumerate(fl) if f in rel), None)
            for k in KS:
                hits[k] += any(f in rel for f in fl[:k])
            rr.append(1 / first if first else 0.0)
            ctx_hit += any(f in rel for f in files(used))
            per_query.append({"query": q["query"], "first_rank": first})
        n = len(qs)
        results[m] = {
            **{f"recall@{k}": hits[k] / n for k in KS},
            "mrr": statistics.mean(rr),
            "context_recall": ctx_hit / n,
            "latency_ms_mean": statistics.mean(lat),
            "latency_ms_p95": sorted(lat)[max(0, int(0.95 * n) - 1)],
            "per_query": per_query,
        }
        r = results[m]
        print(f"{m:22s} R@1={r['recall@1']:.2f} R@3={r['recall@3']:.2f} R@5={r['recall@5']:.2f} "
              f"MRR={r['mrr']:.3f} CtxRecall={r['context_recall']:.2f} "
              f"lat={r['latency_ms_mean']:.0f}ms p95={r['latency_ms_p95']:.0f}ms")

    meta = {"n_queries": len(qs), "repo_id": a.repo_id, "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model, "device": settings.embedding_device,
            "hybrid_alpha": settings.hybrid_alpha, "retrieval_top_k": settings.retrieval_top_k,
            "rerank_top_k": settings.rerank_top_k, "rerank_max_candidates": settings.rerank_max_candidates}
    Path(a.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
