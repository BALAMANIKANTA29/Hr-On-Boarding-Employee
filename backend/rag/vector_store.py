"""
ChromaDB vector store for document retrieval.
"""
from typing import List

import chromadb
from chromadb.config import Settings

from backend.config import config
from backend.rag.embeddings import embedding_generator
from backend.rag.chunking import Chunk
from backend.logging_config import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB vector store for semantic search."""

    def __init__(self):
        self.persist_directory = config.rag.vector_store.persist_directory
        self.collection_name = config.rag.vector_store.collection_name
        self.client = None
        self.collection = None

    def initialize(self) -> None:
        """Initialize ChromaDB client and collection."""
        logger.info("Initializing vector store", persist_dir=self.persist_directory)

        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )

        # Get or create collection with custom embedding function
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": config.rag.vector_store.distance_metric}
        )

        logger.info(
            "Vector store initialized",
            document_count=self.collection.count()
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """Add document chunks to the vector store."""
        if not chunks:
            return

        logger.info("Adding chunks to vector store", count=len(chunks))

        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = embedding_generator.embed_texts(texts)

        # Prepare data for ChromaDB
        ids = [f"{chunk.metadata['source']}_chunk_{chunk.chunk_index}" for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Add in batches to avoid memory issues
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_docs = documents[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size].tolist()
            batch_metadatas = metadatas[i:i + batch_size]

            self.collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
            )

        logger.info(
            "Chunks added to vector store",
            total_count=self.collection.count()
        )

    def search(
        self,
        query: str,
        top_k: int = None,
    ) -> List[dict]:
        """Semantic search for similar documents."""
        top_k = top_k or config.rag.bm25.top_k

        # Generate query embedding
        query_embedding = embedding_generator.embed_query(query)

        # Search ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        retrieved = []
        if results and results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                retrieved.append({
                    "id": doc_id,
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1 - results["distances"][0][i],  # Convert distance to similarity
                    "source": "vector",
                })

        logger.debug("Vector search completed", results_count=len(retrieved))
        return retrieved

    def delete_collection(self) -> None:
        """Delete the collection (for re-ingestion)."""
        if self.client:
            collections = [c.name for c in self.client.list_collections()]
            if self.collection_name in collections:
                self.client.delete_collection(self.collection_name)
                logger.info("Collection deleted", name=self.collection_name)

    def get_document_count(self) -> int:
        """Get the number of documents in the collection."""
        if self.collection:
            return self.collection.count()
        return 0


# Global vector store instance
vector_store = VectorStore()
