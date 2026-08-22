"""
FastAPI application entry point.
"""
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import config
from backend.database.database import db
from backend.database.task_repository import TaskRepository
from backend.rag.vector_store import vector_store
from backend.rag.embeddings import embedding_generator
from backend.rag.reranker import reranker
from backend.rag.ingestion import document_ingestor
from backend.chat import chat_service
from backend.logging_config import setup_logging, get_logger

logger = get_logger(__name__)


# ─── Request / Response Models ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    sources: List[dict] = []
    conversation_id: str
    tasks_updated: bool = False


class TaskRequest(BaseModel):
    title: str
    priority: str = "MEDIUM"
    category: str = "GENERAL"
    description: Optional[str] = None
    due_days: Optional[int] = None
    source_document: Optional[str] = None


class TaskUpdateRequest(BaseModel):
    status: str


class TaskResponse(BaseModel):
    id: int
    title: str
    description: Optional[str] = None
    status: str
    priority: str
    category: str
    due_date: Optional[str] = None
    source_document: Optional[str] = None
    is_completed: bool
    created_at: str
    updated_at: str


class TaskListResponse(BaseModel):
    tasks: List[TaskResponse]
    counts: dict


class IngestResponse(BaseModel):
    documents_processed: int
    total_chunks: int
    errors: List[dict]


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - initialize and cleanup resources."""
    setup_logging(config.log_level)
    logger.info("Starting HR Onboarding AI Assistant")

    # Ensure data directory exists
    os.makedirs("./data", exist_ok=True)
    os.makedirs(config.docs_directory, exist_ok=True)

    # Initialize database
    await db.initialize()

    # Initialize RAG components
    vector_store.initialize()
    embedding_generator.initialize()
    reranker.initialize()

    # Ingest documents if vector store is empty
    if vector_store.get_document_count() == 0:
        logger.info("Vector store empty, ingesting documents")
        document_ingestor.ingest_directory()

    logger.info("Application started successfully")

    yield

    # Cleanup
    await db.close()
    logger.info("Application shutdown complete")


# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="HR Onboarding AI Assistant",
    description="An AI-powered HR onboarding assistant with RAG and task management",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Dependencies ─────────────────────────────────────────────────────────────

async def get_session():
    """Dependency to get an async DB session."""
    async with db.get_session() as session:
        yield session


# ─── Chat Endpoints ──────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session: AsyncSession = Depends(get_session),
):
    """Process a chat message and return the AI response."""
    try:
        result = await chat_service.process_message(
            message=request.message,
            conversation_id=request.conversation_id,
            session=session,
        )
        return ChatResponse(**result)
    except Exception as e:
        logger.error("Chat endpoint failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


# ─── Task Endpoints ──────────────────────────────────────────────────────────

@app.get("/api/tasks", response_model=TaskListResponse)
async def list_tasks(
    status: Optional[str] = None,
    category: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """List all tasks with optional filters."""
    repo = TaskRepository(session)
    tasks = await repo.list_tasks(status=status, category=category)
    counts = await repo.count_tasks_by_status()

    return TaskListResponse(
        tasks=[TaskResponse(**t.to_dict()) for t in tasks],
        counts=counts,
    )


@app.post("/api/tasks", response_model=TaskResponse)
async def create_task(
    request: TaskRequest,
    session: AsyncSession = Depends(get_session),
):
    """Create a new task."""
    repo = TaskRepository(session)

    due_date = None
    if request.due_days:
        due_date = datetime.now() + timedelta(days=request.due_days)

    task = await repo.create_task(
        title=request.title,
        priority=request.priority,
        category=request.category,
        description=request.description,
        due_date=due_date,
        source_document=request.source_document,
    )

    return TaskResponse(**task.to_dict())


@app.get("/api/tasks/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get a specific task by ID."""
    repo = TaskRepository(session)
    task = await repo.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    return TaskResponse(**task.to_dict())


@app.patch("/api/tasks/{task_id}", response_model=TaskResponse)
async def update_task_status(
    task_id: int,
    request: TaskUpdateRequest,
    session: AsyncSession = Depends(get_session),
):
    """Update a task's status."""
    repo = TaskRepository(session)
    task = await repo.update_task_status(task_id, request.status)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    return TaskResponse(**task.to_dict())


@app.delete("/api/tasks/{task_id}")
async def delete_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Delete a task."""
    repo = TaskRepository(session)
    success = await repo.delete_task(task_id)

    if not success:
        raise HTTPException(status_code=404, detail="Task not found")

    return {"message": "Task deleted successfully"}


# ─── Admin Endpoints ─────────────────────────────────────────────────────────

@app.post("/api/admin/ingest", response_model=IngestResponse)
async def ingest_documents(force: bool = False):
    """Trigger document ingestion (admin endpoint)."""
    try:
        stats = document_ingestor.ingest_directory(force_reindex=force)
        return IngestResponse(**stats)
    except Exception as e:
        logger.error("Ingestion failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "documents_indexed": vector_store.get_document_count(),
    }


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
