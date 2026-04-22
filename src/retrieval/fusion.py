"""Hybrid retrieval fusion: weighted combination and Reciprocal Rank Fusion (RRF)."""

from collections import defaultdict


def fuse_weighted(
    sparse_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    alpha: float = 0.5,
) -> list[tuple[str, float]]:
    """Fuse sparse and dense results with weighted score combination.

    Args:
        sparse_results: (doc_id, score) pairs from BM25
        dense_results: (doc_id, score) pairs from dense retriever
        alpha: weight for sparse scores (1-alpha for dense)

    Returns:
        Fused (doc_id, score) pairs sorted by combined score
    """
    ms = max((s for _, s in sparse_results), default=1) or 1
    md = max((s for _, s in dense_results), default=1) or 1

    scores: dict[str, float] = defaultdict(float)
    for doc_id, s in sparse_results:
        scores[doc_id] += alpha * (s / ms)
    for doc_id, s in dense_results:
        scores[doc_id] += (1 - alpha) * (s / md)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def fuse_rrf(
    sparse_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (RRF) for combining ranked lists.

    Args:
        sparse_results: (doc_id, score) from BM25
        dense_results: (doc_id, score) from dense retriever
        k: RRF smoothing constant

    Returns:
        Fused (doc_id, score) pairs sorted by RRF score
    """
    scores: dict[str, float] = defaultdict(float)
    for rank, (doc_id, _) in enumerate(sparse_results):
        scores[doc_id] += 1 / (k + rank + 1)
    for rank, (doc_id, _) in enumerate(dense_results):
        scores[doc_id] += 1 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def calibrate_alpha(
    queries: list[dict],
    sparse_search_fn,
    dense_search_fn,
    metric_fn,
    alpha_grid: list[float] | None = None,
    sample_size: int = 30,
) -> dict[str, float]:
    """Calibrate per-query-type fusion alpha on held-out queries.

    Returns:
        Dict mapping query_type -> optimal alpha
    """
    import random

    if alpha_grid is None:
        alpha_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]

    # Group by query type
    by_type: dict[str, list] = {}
    for q in queries:
        qt = q["type"]
        if qt not in by_type:
            by_type[qt] = []
        by_type[qt].append(q)

    qt_alpha = {}
    for qt, pool in by_type.items():
        sample = random.sample(pool, min(sample_size, len(pool)))
        best_alpha, best_score = 0.5, -1

        for alpha in alpha_grid:
            total = 0
            for q in sample:
                sp = sparse_search_fn(q["query_sparse"], 100)
                dn = dense_search_fn(q["query_dense"], 100)
                fused = fuse_weighted(sp, dn, alpha)
                total += metric_fn([d for d, _ in fused], q["relevant"])
            avg = total / len(sample)
            if avg > best_score:
                best_score = avg
                best_alpha = alpha

        qt_alpha[qt] = best_alpha

    return qt_alpha
