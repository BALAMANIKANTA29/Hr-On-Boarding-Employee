"""
Integration tests for the FastAPI endpoints.
"""
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch, MagicMock

from backend.main import app


@pytest.fixture
def mock_db_session():
    """Mock database session."""
    session = AsyncMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)
    return session


class TestHealthEndpoint:
    """Tests for the /api/health endpoint."""

    @pytest.mark.asyncio
    async def test_health_check(self):
        """Test health check returns healthy status."""
        with patch('backend.main.vector_store') as mock_vs:
            mock_vs.get_document_count.return_value = 42

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.get("/api/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestChatEndpoint:
    """Tests for the /api/chat endpoint."""

    @pytest.mark.asyncio
    async def test_chat_basic_response(self, mock_db_session):
        """Test basic chat response structure."""
        mock_process = AsyncMock(return_value={
            "response": "Test response from AI",
            "sources": [],
            "conversation_id": "abc123",
            "tasks_updated": False,
        })

        with patch('backend.main.chat_service') as mock_chat_service, \
             patch('backend.main.db') as mock_db:

            mock_chat_service.process_message = mock_process
            mock_db.get_session.return_value.__aenter__ = AsyncMock(return_value=mock_db_session)
            mock_db.get_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.post("/api/chat", json={
                    "message": "Hello, what is the leave policy?",
                })

        assert response.status_code == 200
        data = response.json()
        assert "response" in data
        assert "conversation_id" in data
        assert "sources" in data
        assert "tasks_updated" in data

    @pytest.mark.asyncio
    async def test_chat_with_conversation_id(self, mock_db_session):
        """Test chat with existing conversation ID."""
        mock_process = AsyncMock(return_value={
            "response": "Continuing conversation...",
            "sources": [{"name": "leave_policy", "excerpt": "15 days PTO"}],
            "conversation_id": "existing_conv",
            "tasks_updated": False,
        })

        with patch('backend.main.chat_service') as mock_chat_service, \
             patch('backend.main.db') as mock_db:

            mock_chat_service.process_message = mock_process
            mock_db.get_session.return_value.__aenter__ = AsyncMock(return_value=mock_db_session)
            mock_db.get_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.post("/api/chat", json={
                    "message": "Tell me more",
                    "conversation_id": "existing_conv",
                })

        assert response.status_code == 200
        data = response.json()
        assert data["conversation_id"] == "existing_conv"
        assert len(data["sources"]) == 1


class TestTaskEndpoints:
    """Tests for the /api/tasks endpoints."""

    @pytest.mark.asyncio
    async def test_list_tasks_empty(self, mock_db_session):
        """Test listing tasks when no tasks exist."""
        mock_repo = AsyncMock()
        mock_repo.list_tasks.return_value = []
        mock_repo.count_tasks_by_status.return_value = {}

        with patch('backend.main.TaskRepository', return_value=mock_repo), \
             patch('backend.main.db') as mock_db:

            mock_db.get_session.return_value.__aenter__ = AsyncMock(return_value=mock_db_session)
            mock_db.get_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.get("/api/tasks")

        assert response.status_code == 200
        data = response.json()
        assert data["tasks"] == []
        assert data["counts"] == {}

    @pytest.mark.asyncio
    async def test_delete_task_not_found(self, mock_db_session):
        """Test deleting a task that doesn't exist returns 404."""
        mock_repo = AsyncMock()
        mock_repo.delete_task.return_value = False

        with patch('backend.main.TaskRepository', return_value=mock_repo), \
             patch('backend.main.db') as mock_db:

            mock_db.get_session.return_value.__aenter__ = AsyncMock(return_value=mock_db_session)
            mock_db.get_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.delete("/api/tasks/999")

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_not_found(self, mock_db_session):
        """Test getting a task that doesn't exist returns 404."""
        mock_repo = AsyncMock()
        mock_repo.get_task.return_value = None

        with patch('backend.main.TaskRepository', return_value=mock_repo), \
             patch('backend.main.db') as mock_db:

            mock_db.get_session.return_value.__aenter__ = AsyncMock(return_value=mock_db_session)
            mock_db.get_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test"
            ) as client:
                response = await client.get("/api/tasks/999")

        assert response.status_code == 404
