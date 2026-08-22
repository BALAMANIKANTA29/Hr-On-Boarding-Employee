"""
Cross-encoder reranker for improving retrieval quality.
"""
from typing import List

from sentence_transformers import CrossEncoder

from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


class Reranker:
    """Cross-encoder reranker for result refinement."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.rag.reranker.model_name
        self.model = None
        self.threshold = config.rag.reranker.threshold
        logger.info("Initializing reranker", model=self.model_name)

    def initialize(self) -> None:
        """Lazy load the reranker model."""
        if self.model is None:
            self.model = CrossEncoder(self.model_name)
            logger.info("Reranker model loaded")

    def rerank(
        self,
        query: str,
        documents: List[dict],
        top_k: int = None,
    ) -> List[dict]:
        """Rerank documents based on relevance to query."""
        self.initialize()

        if not documents:
            return []

        top_k = top_k or config.rag.reranker.top_k

        # Prepare pairs for cross-encoder
        pairs = [[query, doc["content"]] for doc in documents]

        # Get relevance scores
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Combine scores with documents
        scored_docs = []
        for doc, score in zip(documents, scores):
            scored_docs.append({
                **doc,
                "reranker_score": float(score),
            })

        # Sort by reranker score (descending)
        scored_docs.sort(key=lambda x: x["reranker_score"], reverse=True)

        # Apply threshold and limit to top_k
        results = [
            doc for doc in scored_docs[:top_k]
            if doc["reranker_score"] >= self.threshold
        ]

        logger.debug(
            "Reranking completed",
            input_count=len(documents),
            output_count=len(results),
            threshold=self.threshold
        )

        return results


# Global reranker instance
reranker = Reranker()
