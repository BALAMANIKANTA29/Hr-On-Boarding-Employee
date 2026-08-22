"""
Document ingestion pipeline.
"""
import os
from pathlib import Path
from typing import List

from pypdf import PdfReader

from backend.config import config
from backend.rag.chunking import DocumentChunker, Chunk
from backend.rag.vector_store import vector_store
from backend.rag.bm25 import bm25_retriever
from backend.logging_config import get_logger

logger = get_logger(__name__)


class DocumentIngestor:
    """Ingest PDF and Markdown documents into the RAG system."""

    def __init__(self):
        self.chunker = DocumentChunker()
        self.all_chunks: List[dict] = []

    def ingest_directory(
        self,
        directory: str = None,
        force_reindex: bool = False,
    ) -> dict:
        """Ingest all documents (PDF and Markdown) from a directory."""
        directory = directory or config.docs_directory
        stats = {
            "documents_processed": 0,
            "total_chunks": 0,
            "errors": [],
        }

        logger.info("Starting document ingestion", directory=directory)

        # Clear existing data if force reindex
        if force_reindex:
            self._clear_indexes()

        dir_path = Path(directory)
        if not dir_path.exists():
            logger.warning("Documents directory not found", path=directory)
            return stats

        # Find all PDF and Markdown files
        doc_files = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.md"))
        logger.info("Found document files", count=len(doc_files))

        for doc_path in doc_files:
            try:
                if doc_path.suffix.lower() == ".pdf":
                    doc_stats = self.ingest_pdf(str(doc_path))
                else:
                    doc_stats = self.ingest_markdown(str(doc_path))
                stats["documents_processed"] += 1
                stats["total_chunks"] += doc_stats["chunks_created"]
            except Exception as e:
                logger.error(
                    "Failed to ingest document",
                    file=doc_path.name,
                    error=str(e)
                )
                stats["errors"].append({
                    "file": doc_path.name,
                    "error": str(e)
                })

        # Update BM25 index with all chunks
        if self.all_chunks:
            bm25_retriever.update_index(self.all_chunks)

        logger.info(
            "Document ingestion completed",
            documents=stats["documents_processed"],
            chunks=stats["total_chunks"],
            errors=len(stats["errors"])
        )

        return stats

    def ingest_pdf(self, pdf_path: str) -> dict:
        """Ingest a single PDF file."""
        logger.info("Ingesting PDF", file=pdf_path)

        text = self._extract_pdf_text(pdf_path)

        if not text.strip():
            logger.warning("No text extracted from PDF", file=pdf_path)
            return {"chunks_created": 0}

        return self._ingest_text(text, pdf_path)

    def ingest_markdown(self, md_path: str) -> dict:
        """Ingest a single Markdown file."""
        logger.info("Ingesting Markdown", file=md_path)

        with open(md_path, "r", encoding="utf-8") as f:
            text = f.read()

        if not text.strip():
            logger.warning("No text in Markdown file", file=md_path)
            return {"chunks_created": 0}

        return self._ingest_text(text, md_path)

    def _ingest_text(self, text: str, file_path: str) -> dict:
        """Common ingestion logic for any text content."""
        source_name = Path(file_path).stem
        metadata = {
            "source": source_name,
            "file_path": file_path,
            "file_name": Path(file_path).name,
        }

        # Chunk the document
        chunks = self.chunker.chunk_text(text, metadata)

        # Add to vector store
        vector_store.add_chunks(chunks)

        # Store for BM25 indexing
        for chunk in chunks:
            self.all_chunks.append({
                "id": f"{source_name}_chunk_{chunk.chunk_index}",
                "content": chunk.content,
                "metadata": chunk.metadata,
            })

        logger.info(
            "Document ingested successfully",
            file=file_path,
            chunks=len(chunks)
        )

        return {"chunks_created": len(chunks)}

    def _extract_pdf_text(self, pdf_path: str) -> str:
        """Extract text content from a PDF file."""
        reader = PdfReader(pdf_path)
        text_parts = []

        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")

        return "\n\n".join(text_parts)

    def _clear_indexes(self) -> None:
        """Clear existing vector and BM25 indexes."""
        logger.info("Clearing existing indexes")
        vector_store.delete_collection()
        vector_store.initialize()
        self.all_chunks = []


# Global document ingestor instance
document_ingestor = DocumentIngestor()
