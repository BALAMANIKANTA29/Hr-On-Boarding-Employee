"""
Unit tests for the hybrid retriever.
"""
import pytest
from unittest.mock import Mock, patch


from backend.rag.retriever import HybridRetriever


class TestHybridRetriever:
    """Tests for the HybridRetriever class."""

    @pytest.fixture
    def retriever(self):
        return HybridRetriever(vector_weight=0.6, bm25_weight=0.4)

    def test_initialization(self, retriever):
        """Test retriever initializes with correct weights."""
        assert retriever.vector_weight == 0.6
        assert retriever.bm25_weight == 0.4
        assert retriever.final_top_k == 5

    def test_merge_results_vector_only(self, retriever):
        """Test merging results from vector search only."""
        vector_results = [
            {
                "id": "doc1_chunk_0",
                "content": "Health insurance starts after 30 days",
                "metadata": {"source": "benefits_policy"},
                "score": 0.85,
                "source": "vector",
            },
            {
                "id": "doc2_chunk_0",
                "content": "PTO accrual begins immediately",
                "metadata": {"source": "leave_policy"},
                "score": 0.72,
                "source": "vector",
            },
        ]

        merged = retriever._merge_results(vector_results, [])

        assert len(merged) == 2
        assert merged[0]["id"] == "doc1_chunk_0"
        assert abs(merged[0]["combined_score"] - 0.85 * 0.6) < 1e-9
        assert merged[1]["id"] == "doc2_chunk_0"

    def test_merge_results_bm25_only(self, retriever):
        """Test merging results from BM25 search only."""
        bm25_results = [
            {
                "id": "doc3_chunk_0",
                "content": "VPN setup required for remote work",
                "metadata": {"source": "it_setup"},
                "score": 5.2,
                "source": "bm25",
            },
        ]

        merged = retriever._merge_results([], bm25_results)

        assert len(merged) == 1
        assert merged[0]["id"] == "doc3_chunk_0"
        assert abs(merged[0]["combined_score"] - 5.2 * 0.4) < 1e-9
        assert merged[0]["vector_score"] == 0
        assert abs(merged[0]["bm25_score"] - 5.2 * 0.4) < 1e-9

    def test_merge_results_hybrid(self, retriever):
        """Test merging results from both search methods."""
        vector_results = [
            {
                "id": "doc1_chunk_0",
                "content": "Health insurance",
                "metadata": {"source": "benefits_policy"},
                "score": 0.8,
                "source": "vector",
            },
        ]
        bm25_results = [
            {
                "id": "doc1_chunk_0",
                "content": "Health insurance",
                "metadata": {"source": "benefits_policy"},
                "score": 4.0,
                "source": "bm25",
            },
            {
                "id": "doc2_chunk_0",
                "content": "Other content",
                "metadata": {"source": "other"},
                "score": 3.0,
                "source": "bm25",
            },
        ]

        merged = retriever._merge_results(vector_results, bm25_results)

        assert len(merged) == 2
        doc1 = next(d for d in merged if d["id"] == "doc1_chunk_0")
        assert doc1["source"] == "hybrid"
        assert abs(doc1["vector_score"] - 0.8 * 0.6) < 1e-9
        assert abs(doc1["bm25_score"] - 4.0 * 0.4) < 1e-9
        assert abs(doc1["combined_score"] - (0.8 * 0.6 + 4.0 * 0.4)) < 1e-9

    def test_merge_results_deduplication(self, retriever):
        """Test that duplicate documents are properly merged."""
        vector_results = [
            {"id": "doc1", "content": "Content", "metadata": {}, "score": 0.9, "source": "vector"},
        ]
        bm25_results = [
            {"id": "doc1", "content": "Content", "metadata": {}, "score": 3.0, "source": "bm25"},
        ]

        merged = retriever._merge_results(vector_results, bm25_results)

        assert len(merged) == 1
        assert merged[0]["id"] == "doc1"
        assert merged[0]["source"] == "hybrid"

    def test_merge_results_empty(self, retriever):
        """Test merging empty result sets."""
        merged = retriever._merge_results([], [])
        assert len(merged) == 0

    def test_merge_results_sorting(self, retriever):
        """Test that results are sorted by combined score."""
        vector_results = [
            {"id": "low", "content": "Low", "metadata": {}, "score": 0.3, "source": "vector"},
            {"id": "high", "content": "High", "metadata": {}, "score": 0.9, "source": "vector"},
            {"id": "mid", "content": "Mid", "metadata": {}, "score": 0.6, "source": "vector"},
        ]

        merged = retriever._merge_results(vector_results, [])

        assert merged[0]["id"] == "high"
        assert merged[1]["id"] == "mid"
        assert merged[2]["id"] == "low"


class TestHybridRetrieverIntegration:
    """Integration tests for the hybrid retriever using mocks."""

    @pytest.fixture
    def mock_vector_store(self):
        return Mock()

    @pytest.fixture
    def mock_bm25(self):
        return Mock()

    @pytest.fixture
    def mock_reranker(self):
        return Mock()

    def test_retrieve_no_results(self, mock_vector_store, mock_bm25, mock_reranker):
        """Test retrieval when no results are found."""
        mock_vector_store.search.return_value = []
        mock_bm25.search.return_value = []

        with patch('backend.rag.retriever.vector_store', mock_vector_store), \
             patch('backend.rag.retriever.bm25_retriever', mock_bm25), \
             patch('backend.rag.retriever.reranker', mock_reranker):

            retriever = HybridRetriever()
            results, has_evidence = retriever.retrieve("test query")

            assert results == []
            assert has_evidence is False
            mock_reranker.rerank.assert_not_called()

    def test_retrieve_with_results(self, mock_vector_store, mock_bm25, mock_reranker):
        """Test retrieval with results above threshold."""
        mock_vector_store.search.return_value = [
            {"id": "doc1", "content": "Content 1", "metadata": {"source": "test"}, "score": 0.8, "source": "vector"},
        ]
        mock_bm25.search.return_value = [
            {"id": "doc1", "content": "Content 1", "metadata": {"source": "test"}, "score": 3.0, "source": "bm25"},
        ]
        mock_reranker.rerank.return_value = [
            {"id": "doc1", "content": "Content 1", "metadata": {"source": "test"},
             "reranker_score": 0.8, "source": "hybrid"},
        ]

        with patch('backend.rag.retriever.vector_store', mock_vector_store), \
             patch('backend.rag.retriever.bm25_retriever', mock_bm25), \
             patch('backend.rag.retriever.reranker', mock_reranker):

            retriever = HybridRetriever()
            results, has_evidence = retriever.retrieve("test query")

            assert len(results) == 1
            assert has_evidence is True
            mock_reranker.rerank.assert_called_once()

    def test_retrieve_below_threshold(self, mock_vector_store, mock_bm25, mock_reranker):
        """Test retrieval when reranked results are below threshold."""
        mock_vector_store.search.return_value = [
            {"id": "doc1", "content": "Content 1", "metadata": {"source": "test"}, "score": 0.5, "source": "vector"},
        ]
        mock_bm25.search.return_value = []
        mock_reranker.rerank.return_value = [
            {"id": "doc1", "content": "Content 1", "metadata": {"source": "test"},
             "reranker_score": 0.1, "source": "vector"},
        ]

        with patch('backend.rag.retriever.vector_store', mock_vector_store), \
             patch('backend.rag.retriever.bm25_retriever', mock_bm25), \
             patch('backend.rag.retriever.reranker', mock_reranker):

            retriever = HybridRetriever()
            results, has_evidence = retriever.retrieve("test query")

            # Result filtered out; threshold is 0.3
            assert len(results) == 0
            assert has_evidence is False
