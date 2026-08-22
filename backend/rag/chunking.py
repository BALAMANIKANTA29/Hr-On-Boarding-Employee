"""
Document chunking strategies for RAG.
"""
import re
from dataclasses import dataclass
from typing import List

from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A chunk of text from a document."""
    content: str
    metadata: dict
    chunk_index: int

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "metadata": self.metadata,
            "chunk_index": self.chunk_index,
        }


class DocumentChunker:
    """Chunk documents for RAG ingestion."""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or config.rag.chunk_size
        self.chunk_overlap = chunk_overlap or config.rag.chunk_overlap
        logger.info(
            "Initialized chunker",
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap
        )

    def chunk_text(
        self,
        text: str,
        metadata: dict,
    ) -> List[Chunk]:
        """Split text into overlapping chunks."""
        chunks = []

        # Clean and normalize text
        text = self._clean_text(text)

        if not text.strip():
            return chunks

        # Split by paragraphs first for semantic boundaries
        paragraphs = text.split("\n\n")

        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If adding this paragraph exceeds chunk size, save current and start new
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, metadata, chunk_index))
                    chunk_index += 1

                    # Calculate overlap
                    overlap_text = self._get_overlap(current_chunk)
                    current_chunk = overlap_text + "\n\n" + para if overlap_text else para
                else:
                    # Single paragraph exceeds chunk size - split by sentences
                    sub_chunks = self._chunk_long_paragraph(para, metadata, chunk_index)
                    chunks.extend(sub_chunks)
                    chunk_index += len(sub_chunks)
                    current_chunk = ""
            else:
                current_chunk = current_chunk + "\n\n" + para if current_chunk else para

        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append(self._create_chunk(current_chunk, metadata, chunk_index))

        logger.info("Chunked document", total_chunks=len(chunks))
        return chunks

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def _create_chunk(self, content: str, metadata: dict, index: int) -> Chunk:
        """Create a Chunk object with metadata."""
        chunk_metadata = {
            **metadata,
            "chunk_size": len(content),
            "chunk_index": index,
        }
        return Chunk(content=content.strip(), metadata=chunk_metadata, chunk_index=index)

    def _get_overlap(self, text: str) -> str:
        """Extract overlap text from end of chunk."""
        if len(text) <= self.chunk_overlap:
            return text

        # Find a good break point
        overlap = text[-self.chunk_overlap:]

        # Try to break at a sentence or paragraph boundary
        for sep in ["\n\n", ". ", "! ", "? "]:
            idx = overlap.find(sep)
            if idx > 0:
                return overlap[idx + len(sep):]

        return overlap

    def _chunk_long_paragraph(
        self,
        paragraph: str,
        metadata: dict,
        start_index: int,
    ) -> List[Chunk]:
        """Handle paragraphs that exceed chunk size."""
        chunks = []

        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', paragraph)

        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) > self.chunk_size:
                if current:
                    chunks.append(self._create_chunk(current, metadata, start_index + len(chunks)))
                current = sentence
            else:
                current = current + " " + sentence if current else sentence

        if current.strip():
            chunks.append(self._create_chunk(current, metadata, start_index + len(chunks)))

        return chunks
