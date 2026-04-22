"""Faithfulness and hallucination detection for RAG answers."""

import re


# Domain-specific token patterns
_TMPL_RE = re.compile(r"T[0-9a-f]{8}")       # template IDs
_COMP_RE = re.compile(r"COMP_[A-Za-z.$]+")   # component tokens
_BLK_RE = re.compile(r"blk_[-]?[0-9]+")      # block IDs


def extract_domain_tokens(text: str) -> set[str]:
    """Extract template IDs, component tokens, and block IDs from text."""
    return (
        set(_TMPL_RE.findall(text))
        | set(_COMP_RE.findall(text))
        | set(_BLK_RE.findall(text))
    )


def literal_guard(answer: str, context: str) -> float:
    """Check if domain tokens in answer are grounded in context.

    Returns 1.0 if no domain tokens cited, or fraction of grounded tokens.
    """
    ans_tokens = extract_domain_tokens(answer)
    if not ans_tokens:
        return 1.0
    ctx_tokens = extract_domain_tokens(context)
    grounded = ans_tokens & ctx_tokens
    return len(grounded) / len(ans_tokens)


def semantic_similarity(answer: str, context: str) -> float:
    """Word-overlap based semantic similarity (fallback without embedder)."""
    ans_words = set(re.findall(r"[a-zA-Z0-9]{3,}", answer.lower()))
    ctx_words = set(re.findall(r"[a-zA-Z0-9]{3,}", context.lower()))
    if not ans_words or not ctx_words:
        return 0.0
    overlap = len(ans_words & ctx_words)
    return overlap / max(len(ans_words), 1)


def compute_faithfulness(
    answer: str,
    context: str,
    semantic_weight: float = 0.7,
    literal_weight: float = 0.3,
) -> dict:
    """Compute two-component faithfulness metric.

    Components:
        Semantic (weight 0.7): similarity between answer and context
        Literal guard (weight 0.3): checks domain tokens are grounded
    """
    sem_score = semantic_similarity(answer, context)
    lit_score = literal_guard(answer, context)
    combined = semantic_weight * sem_score + literal_weight * lit_score

    return {
        "faithfulness": combined,
        "semantic_similarity": sem_score,
        "literal_guard": lit_score,
        "hallucination_rate": 1.0 - combined,
    }
