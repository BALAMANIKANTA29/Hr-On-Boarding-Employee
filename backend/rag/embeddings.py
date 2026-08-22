"""
Embedding generation using sentence-transformers.
"""
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingGenerator:
    """Generate embeddings using local sentence-transformers model."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.rag.embedding.model_name
        self.model = None
        self.dimension = 384  # bge-small-en-v1.5 dimension
        logger.info("Loading embedding model", model=self.model_name)

    def initialize(self) -> None:
        """Lazy load the model."""
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded", dimension=self.get_dimension())

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        self.initialize()

        embeddings = self.model.encode(
            texts,
            batch_size=config.rag.embedding.batch_size,
            normalize_embeddings=config.rag.embedding.normalize_embeddings,
            show_progress_bar=False,
        )

        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        self.initialize()

        embedding = self.model.encode(
            query,
            normalize_embeddings=config.rag.embedding.normalize_embeddings,
            show_progress_bar=False,
        )

        return embedding

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        self.initialize()
        return self.model.get_sentence_embedding_dimension()


# Global embedding generator instance
embedding_generator = EmbeddingGenerator()
