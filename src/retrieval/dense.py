"""Dense retrieval using sentence transformers (BGE/SBERT) with FAISS indexing."""

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


class DenseRetriever:
    """Dense retrieval with sentence-transformer encoding and FAISS index."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 128):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = None
        self.index = None
        self.doc_ids: list[str] = []
        self.embeddings: np.ndarray | None = None

    def load_model(self) -> None:
        """Load the sentence transformer model."""
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required for dense retrieval")
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def build_index(self, docs: list[str], ids: list[str]) -> None:
        """Encode documents and build FAISS index."""
        if self.model is None:
            self.load_model()

        self.doc_ids = ids
        self.embeddings = self.model.encode(
            docs, batch_size=self.batch_size, show_progress_bar=True, normalize_embeddings=True
        )

        if faiss is not None:
            dim = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.embeddings.astype(np.float32))

    def load_prebuilt(self, embeddings: np.ndarray, ids: list[str]) -> None:
        """Load pre-computed embeddings and build FAISS index."""
        self.doc_ids = ids
        self.embeddings = embeddings

        if faiss is not None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings.astype(np.float32))

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        """Search for similar documents using the dense index."""
        if self.model is None:
            self.load_model()

        q_emb = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        if self.index is not None:
            scores, indices = self.index.search(q_emb, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0 and idx < len(self.doc_ids):
                    results.append((self.doc_ids[idx], float(score)))
            return results

        # Fallback: brute-force cosine similarity
        sims = (self.embeddings @ q_emb.T).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top_idx]

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string."""
        if self.model is None:
            self.load_model()
        return self.model.encode([query], normalize_embeddings=True)
