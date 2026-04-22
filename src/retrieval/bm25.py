"""BM25 sparse retrieval with vocabulary pruning."""

import numpy as np
from collections import Counter


def prune_vocabulary(
    docs: list[str],
    rare_threshold: int = 2,
    common_ratio: float = 0.95,
    target_max: int | None = None,
) -> tuple[set[str], dict]:
    """Remove rare and overly-common terms from the vocabulary.

    Returns:
        keep_set: surviving terms
        stats: pruning statistics
    """
    n = len(docs)
    dfc: dict[str, int] = {}
    for doc in docs:
        for t in set(doc.split()):
            dfc[t] = dfc.get(t, 0) + 1

    cutoff = common_ratio * n
    keep = {t for t, df in dfc.items() if df >= rare_threshold and df <= cutoff}

    if target_max is not None and len(keep) > target_max:
        keep = set(sorted(keep, key=lambda t: dfc[t])[:target_max])

    stats = {
        "total_terms": len(dfc),
        "after_pruning": len(keep),
        "removed_rare": sum(1 for df in dfc.values() if df < rare_threshold),
        "removed_common": sum(1 for df in dfc.values() if df > cutoff),
    }
    return keep, stats


class BM25Index:
    """BM25 inverted index with vocabulary pruning."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.dl: np.ndarray = np.array([])
        self.avgdl: float = 0.0
        self.n: int = 0
        self.idf: dict[str, float] = {}
        self.tf: list[dict[str, int]] = []
        self.vocab_stats: dict = {}

    def build(
        self,
        docs: list[str],
        ids: list[str],
        rare_threshold: int = 2,
        common_threshold: float = 0.95,
    ) -> None:
        """Build BM25 index from documents with vocabulary pruning."""
        keep_set, vstats = prune_vocabulary(docs, rare_threshold, common_threshold)
        self.vocab_stats = vstats
        self.doc_ids = ids
        self.n = len(docs)

        # Tokenize with pruned vocabulary
        tok = []
        for doc in docs:
            filtered = [w for w in doc.split() if w in keep_set]
            tok.append(filtered)

        self.dl = np.array([len(t) for t in tok], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.dl.size > 0 else 1.0

        # Build TF and IDF
        df: dict[str, int] = {}
        self.tf = []
        for tokens in tok:
            tc = Counter(tokens)
            self.tf.append(dict(tc))
            for term in tc:
                df[term] = df.get(term, 0) + 1

        self.idf = {}
        for term, freq in df.items():
            self.idf[term] = np.log((self.n - freq + 0.5) / (freq + 0.5) + 1)

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        """Search the BM25 index, returning (doc_id, score) pairs."""
        q_terms = query.split()
        scores = np.zeros(self.n, dtype=np.float64)

        for term in q_terms:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for i, tf_dict in enumerate(self.tf):
                tf_val = tf_dict.get(term, 0)
                if tf_val == 0:
                    continue
                num = tf_val * (self.k1 + 1)
                den = tf_val + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                scores[i] += idf_val * num / den

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in top_idx if scores[i] > 0]
