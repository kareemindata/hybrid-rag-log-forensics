"""Retrieval and generation evaluation metrics."""

import numpy as np


# ── Retrieval Metrics ──���───────────────────────���───────────────────────────

def compute_ap(retrieved: list[str], relevant: set[str], k: int = 100) -> float:
    """Average Precision at k."""
    hits = score = 0
    for i, doc in enumerate(retrieved[:k]):
        if doc in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k) if relevant else 0.0


def compute_rr(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal Rank."""
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def compute_precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Precision at k."""
    return len(set(retrieved[:k]) & relevant) / k


def compute_recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Recall at k."""
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def compute_ndcg(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_retrieval(
    retrieved: list[str],
    relevant: set[str],
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> dict:
    """Compute all retrieval metrics for a single query."""
    metrics = {
        "AP": compute_ap(retrieved, relevant),
        "RR": compute_rr(retrieved, relevant),
    }
    for k in ks:
        metrics[f"P@{k}"] = compute_precision_at_k(retrieved, relevant, k)
        metrics[f"R@{k}"] = compute_recall_at_k(retrieved, relevant, k)
        metrics[f"NDCG@{k}"] = compute_ndcg(retrieved, relevant, k)
    return metrics


# ── Generation Metrics ─────────────────────────────────────────────────────

def compute_token_f1(answer: str, reference: str) -> float:
    """Token-level F1 between answer and reference text."""
    import re
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "has",
        "have", "not", "its", "can", "use", "only", "above", "your", "list",
    }
    ans_toks = set(re.findall(r"[a-zA-Z0-9]{3,}", answer.lower())) - stop
    ref_toks = set(re.findall(r"[a-zA-Z0-9]{3,}", reference.lower())) - stop
    if not ans_toks or not ref_toks:
        return 0.0
    prec = len(ans_toks & ref_toks) / len(ans_toks)
    rec = len(ans_toks & ref_toks) / len(ref_toks)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def compute_section_completeness(answer: str) -> float:
    """Check if the answer fills all expected analytical sections."""
    sections = ["PATTERNS", "ROOT CAUSE", "COMPONENTS", "OPERATIONS", "SUMMARY"]
    upper = answer.upper()
    filled = sum(
        1 for s in sections
        if s in upper and len(upper.split(s, 1)[-1].strip()) > 5
    )
    return filled / len(sections)
