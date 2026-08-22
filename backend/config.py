"""
Application configuration with environment variable support.
"""
import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMConfig:
    """OpenAI LLM configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    temperature: float = 0.1
    max_tokens: int = 1024
    tool_choice: str = "auto"


@dataclass
class EmbeddingConfig:
    """Embedding model configuration."""
    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    normalize_embeddings: bool = True


@dataclass
class RerankerConfig:
    """Cross-encoder reranker configuration."""
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 10
    threshold: float = 0.3


@dataclass
class VectorStoreConfig:
    """ChromaDB configuration."""
    persist_directory: str = "./data/chroma_db"
    collection_name: str = "hr_documents"
    distance_metric: str = "cosine"


@dataclass
class BM25Config:
    """BM25 keyword search configuration."""
    top_k: int = 10


@dataclass
class RAGConfig:
    """RAG pipeline configuration."""
    chunk_size: int = 512
    chunk_overlap: int = 64
    final_top_k: int = 5
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    bm25: BM25Config = field(default_factory=BM25Config)


@dataclass
class DatabaseConfig:
    """SQLite database configuration."""
    url: str = "sqlite+aiosqlite:///./data/tasks.db"
    echo: bool = False


@dataclass
class MemoryConfig:
    """Conversation memory configuration."""
    max_turns: int = 25


@dataclass
class TaskConfig:
    """Task management configuration."""
    categories: List[str] = field(default_factory=lambda: [
        "IT_SETUP",
        "HR_PAPERWORK",
        "BENEFITS_ENROLLMENT",
        "TRAINING",
        "GENERAL"
    ])
    priorities: List[str] = field(default_factory=lambda: [
        "HIGH",
        "MEDIUM",
        "LOW"
    ])
    statuses: List[str] = field(default_factory=lambda: [
        "PENDING",
        "IN_PROGRESS",
        "COMPLETED"
    ])


@dataclass
class Config:
    """Main application configuration."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    log_level: str = "INFO"
    docs_directory: str = "./documents"


# Global config instance
config = Config()
