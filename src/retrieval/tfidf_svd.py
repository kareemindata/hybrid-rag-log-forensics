"""TF-IDF + SVD baseline retriever."""

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize as sk_normalize
except ImportError:
    TfidfVectorizer = None


class TfidfSvdRetriever:
    """TF-IDF with Truncated SVD dimensionality reduction."""

    def __init__(
        self,
        n_components: int = 64,
        max_features: int = 5_000,
        sublinear_tf: bool = True,
    ):
        self.n_components = n_components
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.vectorizer = None
        self.svd = None
        self.doc_ids: list[str] = []
        self.doc_vecs: np.ndarray | None = None

    def build(self, docs: list[str], ids: list[str]) -> None:
        """Fit TF-IDF + SVD and transform documents."""
        if TfidfVectorizer is None:
            raise ImportError("scikit-learn is required for TF-IDF-SVD retrieval")

        self.doc_ids = ids
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features, sublinear_tf=self.sublinear_tf
        )
        tfidf_matrix = self.vectorizer.fit_transform(docs)

        n_comp = min(self.n_components, tfidf_matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        reduced = self.svd.fit_transform(tfidf_matrix)
        self.doc_vecs = sk_normalize(reduced)

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        """Search using cosine similarity in SVD-reduced space."""
        q_tfidf = self.vectorizer.transform([query])
        q_vec = sk_normalize(self.svd.transform(q_tfidf))

        sims = (self.doc_vecs @ q_vec.T).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top_idx if sims[i] > 0]
