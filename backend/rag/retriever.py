"""
Hybrid retriever combining BM25 and vector search with reranking.
"""
from typing import List, Tuple

from backend.config import config
from backend.rag.vector_store import vector_store
from backend.rag.bm25 import bm25_retriever
from backend.rag.reranker import reranker
from backend.logging_config import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """Hybrid retriever combining keyword and semantic search."""

    def __init__(
        self,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.final_top_k = config.rag.final_top_k
        logger.info(
            "Initialized hybrid retriever",
            vector_weight=vector_weight,
            bm25_weight=bm25_weight
        )

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        min_score: float = None,
    ) -> Tuple[List[dict], bool]:
        """
        Retrieve relevant documents using hybrid search.

        Returns:
            Tuple of (documents, has_sufficient_evidence)
        """
        top_k = top_k or self.final_top_k
        threshold = min_score if min_score is not None else config.rag.reranker.threshold

        logger.info("Starting hybrid retrieval", query=query[:50])

        # Get results from both retrievers
        vector_results = vector_store.search(query, top_k=10)
        bm25_results = bm25_retriever.search(query, top_k=10)

        logger.debug(
            "Initial retrieval results",
            vector_count=len(vector_results),
            bm25_count=len(bm25_results)
        )

        # Merge and deduplicate results
        merged = self._merge_results(vector_results, bm25_results)

        if not merged:
            logger.info("No results found in initial retrieval")
            return [], False

        # Rerank merged results
        reranked = reranker.rerank(query, merged, top_k=10)

        # Apply minimum score filter
        filtered = [
            doc for doc in reranked
            if doc.get("reranker_score", 0) >= threshold
        ]

        # Limit to final top_k
        final_results = filtered[:top_k]

        # Determine if we have sufficient evidence
        has_evidence = (
            len(final_results) > 0 and
            final_results[0].get("reranker_score", 0) >= config.rag.reranker.threshold
        )

        logger.info(
            "Hybrid retrieval completed",
            final_count=len(final_results),
            has_evidence=has_evidence,
            top_score=final_results[0].get("reranker_score", 0) if final_results else 0
        )

        return final_results, has_evidence

    def _merge_results(
        self,
        vector_results: List[dict],
        bm25_results: List[dict],
    ) -> List[dict]:
        """Merge and deduplicate results from both retrievers."""
        merged = {}

        # Process vector results
        for doc in vector_results:
            doc_id = doc["id"]
            merged[doc_id] = {
                **doc,
                "vector_score": doc.get("score", 0) * self.vector_weight,
                "bm25_score": 0,
            }

        # Process BM25 results
        for doc in bm25_results:
            doc_id = doc["id"]
            if doc_id in merged:
                # Document found by both - combine scores
                merged[doc_id]["bm25_score"] = doc.get("score", 0) * self.bm25_weight
                merged[doc_id]["source"] = "hybrid"
            else:
                merged[doc_id] = {
                    **doc,
                    "vector_score": 0,
                    "bm25_score": doc.get("score", 0) * self.bm25_weight,
                }

        # Calculate combined scores
        for doc_id in merged:
            merged[doc_id]["combined_score"] = (
                merged[doc_id]["vector_score"] +
                merged[doc_id]["bm25_score"]
            )

        # Sort by combined score
        merged_list = list(merged.values())
        merged_list.sort(key=lambda x: x["combined_score"], reverse=True)

        return merged_list


# Global hybrid retriever instance
hybrid_retriever = HybridRetriever()
