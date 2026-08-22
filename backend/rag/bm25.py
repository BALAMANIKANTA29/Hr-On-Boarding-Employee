"""
BM25 keyword search for hybrid retrieval.
"""
import re
from typing import List

from rank_bm25 import BM25Okapi

from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


class BM25Retriever:
    """BM25 keyword-based retriever."""

    def __init__(self):
        self.documents: List[dict] = []
        self.tokenized_docs: List[List[str]] = []
        self.bm25: BM25Okapi | None = None

    def initialize(self, documents: List[dict]) -> None:
        """Initialize BM25 with document corpus."""
        self.documents = documents
        self.tokenized_docs = [self._tokenize(doc["content"]) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
        logger.info("BM25 initialized", document_count=len(documents))

    def update_index(self, documents: List[dict]) -> None:
        """Update the BM25 index with new documents."""
        self.initialize(documents)

    def search(self, query: str, top_k: int = None) -> List[dict]:
        """Search for relevant documents using BM25."""
        top_k = top_k or config.rag.bm25.top_k

        if not self.bm25:
            logger.warning("BM25 not initialized")
            return []

        # Tokenize query
        tokenized_query = self._tokenize(query)

        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        # Format results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include documents with positive scores
                results.append({
                    "id": self.documents[idx]["id"],
                    "content": self.documents[idx]["content"],
                    "metadata": self.documents[idx]["metadata"],
                    "score": float(scores[idx]),
                    "source": "bm25",
                })

        logger.debug("BM25 search completed", results_count=len(results))
        return results

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25."""
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens


# Global BM25 retriever instance
bm25_retriever = BM25Retriever()
