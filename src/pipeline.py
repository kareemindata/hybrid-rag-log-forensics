"""End-to-end RAG pipeline orchestration."""

from .retrieval.bm25 import BM25Index
from .retrieval.dense import DenseRetriever
from .retrieval.fusion import fuse_weighted, fuse_rrf
from .generation.llm import InferenceAPIGenerator, build_context_string


class RAGPipeline:
    """Hybrid RAG pipeline combining BM25 + Dense retrieval + LLM generation."""

    def __init__(
        self,
        bm25_index: BM25Index | None = None,
        dense_retriever: DenseRetriever | None = None,
        generator: InferenceAPIGenerator | None = None,
        doc_id_to_text: dict[str, str] | None = None,
        default_alpha: float = 0.5,
        qt_alphas: dict[str, float] | None = None,
    ):
        self.bm25 = bm25_index
        self.dense = dense_retriever
        self.generator = generator
        self.doc_id_to_text = doc_id_to_text or {}
        self.default_alpha = default_alpha
        self.qt_alphas = qt_alphas or {}

    def retrieve(
        self,
        query_sparse: str,
        query_dense: str,
        alpha: float | None = None,
        top_k: int = 100,
        method: str = "hybrid",
    ) -> dict:
        """Run retrieval and return results for all methods.

        Returns dict with keys: bm25, dense, hybrid — each a list of (doc_id, score).
        """
        if alpha is None:
            alpha = self.default_alpha

        results = {"bm25": [], "dense": [], "hybrid": []}

        if self.bm25 is not None:
            results["bm25"] = self.bm25.search(query_sparse, top_k)

        if self.dense is not None:
            results["dense"] = self.dense.search(query_dense, top_k)

        if results["bm25"] and results["dense"]:
            results["hybrid"] = fuse_weighted(
                results["bm25"], results["dense"], alpha=alpha
            )
        elif results["bm25"]:
            results["hybrid"] = results["bm25"]
        elif results["dense"]:
            results["hybrid"] = results["dense"]

        return results

    def generate(
        self,
        query: str,
        retrieved_docs: list[tuple[str, float]],
        max_new_tokens: int = 512,
    ) -> tuple[str, str, list[str]]:
        """Generate analysis from retrieved documents.

        Returns:
            answer: Generated text
            context: Context string that was sent to LLM
            window_ids: Window IDs referenced in context
        """
        context, window_ids = build_context_string(
            retrieved_docs, self.doc_id_to_text
        )
        if not context.strip():
            return "[No documents retrieved — generation skipped]", "", []

        if self.generator is not None:
            answer = self.generator.generate(
                query, context, window_ids, max_new_tokens=max_new_tokens
            )
        else:
            answer = "[No generator configured — showing retrieval results only]"

        return answer, context, window_ids

    def query(
        self,
        query_sparse: str,
        query_dense: str,
        alpha: float | None = None,
        top_k: int = 100,
        generate: bool = True,
    ) -> dict:
        """Full RAG pipeline: retrieve + generate.

        Returns dict with retrieval results, generated answer, and metadata.
        """
        retrieval = self.retrieve(query_sparse, query_dense, alpha, top_k)

        result = {
            "retrieval": retrieval,
            "answer": None,
            "context": None,
            "window_ids": None,
        }

        if generate:
            # Use hybrid results for generation
            docs = retrieval.get("hybrid", retrieval.get("bm25", []))
            answer, context, window_ids = self.generate(query_dense, docs)
            result["answer"] = answer
            result["context"] = context
            result["window_ids"] = window_ids

        return result
