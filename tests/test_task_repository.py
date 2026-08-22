"""
Unit tests for the task repository.
"""
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

from backend.database.models import Task, TaskStatus, TaskPriority, TaskCategory
from backend.database.task_repository import TaskRepository


@pytest.fixture
def mock_session():
    session = AsyncMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.add = MagicMock()
    session.delete = AsyncMock()
    return session


@pytest.fixture
def repo(mock_session):
    return TaskRepository(mock_session)


@pytest.fixture
def sample_task():
    task = Task(
        id=1,
        title="Set up VPN",
        description="Configure VPN access for remote work",
        status=TaskStatus.PENDING,
        priority=TaskPriority.HIGH,
        category=TaskCategory.IT_SETUP,
        due_date=None,
        source_document="it_setup",
        is_completed=False,
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
    )
    return task


class TestTaskRepository:
    """Tests for TaskRepository CRUD operations."""

    @pytest.mark.asyncio
    async def test_create_task(self, repo, mock_session, sample_task):
        """Test creating a new task."""
        mock_session.refresh.side_effect = lambda obj: None
        # Simulate the task being populated after refresh
        async def fake_refresh(obj):
            obj.id = 1
            obj.created_at = datetime(2024, 1, 1)
            obj.updated_at = datetime(2024, 1, 1)
        mock_session.refresh = fake_refresh

        task = await repo.create_task(
            title="Set up VPN",
            priority="HIGH",
            category="IT_SETUP",
            description="Configure VPN access for remote work",
            source_document="it_setup",
        )

        assert mock_session.add.called
        assert task.title == "Set up VPN"
        assert task.status == TaskStatus.PENDING
        assert task.priority == TaskPriority.HIGH

    @pytest.mark.asyncio
    async def test_get_task_found(self, repo, mock_session, sample_task):
        """Test getting a task that exists."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_task
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repo.get_task(1)

        assert result is not None
        assert result.id == 1
        assert result.title == "Set up VPN"

    @pytest.mark.asyncio
    async def test_get_task_not_found(self, repo, mock_session):
        """Test getting a task that doesn't exist."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repo.get_task(999)

        assert result is None

    @pytest.mark.asyncio
    async def test_list_tasks_all(self, repo, mock_session, sample_task):
        """Test listing all tasks."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_task]
        mock_session.execute = AsyncMock(return_value=mock_result)

        results = await repo.list_tasks()

        assert len(results) == 1
        assert results[0].title == "Set up VPN"

    @pytest.mark.asyncio
    async def test_list_tasks_empty(self, repo, mock_session):
        """Test listing tasks when there are none."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        results = await repo.list_tasks()

        assert results == []

    @pytest.mark.asyncio
    async def test_update_task_status(self, repo, mock_session, sample_task):
        """Test updating task status."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_task
        mock_session.execute = AsyncMock(return_value=mock_result)

        async def fake_refresh(obj):
            pass
        mock_session.refresh = fake_refresh

        result = await repo.update_task_status(1, "COMPLETED")

        assert mock_session.commit.called
        assert sample_task.status == TaskStatus.COMPLETED
        assert sample_task.is_completed is True

    @pytest.mark.asyncio
    async def test_update_task_status_not_found(self, repo, mock_session):
        """Test updating status of non-existent task."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repo.update_task_status(999, "COMPLETED")

        assert result is None
        assert not mock_session.commit.called

    @pytest.mark.asyncio
    async def test_delete_task(self, repo, mock_session, sample_task):
        """Test deleting a task."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_task
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repo.delete_task(1)

        assert result is True
        assert mock_session.delete.called
        assert mock_session.commit.called

    @pytest.mark.asyncio
    async def test_delete_task_not_found(self, repo, mock_session):
        """Test deleting a non-existent task."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repo.delete_task(999)

        assert result is False
        assert not mock_session.delete.called

    @pytest.mark.asyncio
    async def test_complete_task(self, repo, mock_session, sample_task):
        """Test completing a task via convenience method."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_task
        mock_session.execute = AsyncMock(return_value=mock_result)

        async def fake_refresh(obj):
            pass
        mock_session.refresh = fake_refresh

        result = await repo.complete_task(1)

        assert result.status == TaskStatus.COMPLETED
        assert result.is_completed is True

    @pytest.mark.asyncio
    async def test_count_tasks_by_status(self, repo, mock_session):
        """Test counting tasks by status."""
        mock_result = MagicMock()
        mock_result.all.return_value = [
            (TaskStatus.PENDING, 5),
            (TaskStatus.COMPLETED, 3),
        ]
        mock_session.execute = AsyncMock(return_value=mock_result)

        counts = await repo.count_tasks_by_status()

        assert counts["PENDING"] == 5
        assert counts["COMPLETED"] == 3


class TestTaskModel:
    """Tests for the Task model."""

    def test_to_dict(self, sample_task):
        """Test converting task to dictionary."""
        result = sample_task.to_dict()

        assert result["id"] == 1
        assert result["title"] == "Set up VPN"
        assert result["status"] == "PENDING"
        assert result["priority"] == "HIGH"
        assert result["category"] == "IT_SETUP"
        assert result["is_completed"] is False
        assert "created_at" in result
        assert "updated_at" in result

    def test_to_dict_with_due_date(self, sample_task):
        """Test to_dict with due date."""
        due_date = datetime(2024, 2, 1)
        sample_task.due_date = due_date

        result = sample_task.to_dict()

        assert result["due_date"] == "2024-02-01T00:00:00"

    def test_to_dict_without_due_date(self, sample_task):
        """Test to_dict without due date."""
        sample_task.due_date = None

        result = sample_task.to_dict()

        assert result["due_date"] is None

    def test_task_status_values(self):
        """Test that TaskStatus enum has expected values."""
        assert TaskStatus.PENDING == "PENDING"
        assert TaskStatus.IN_PROGRESS == "IN_PROGRESS"
        assert TaskStatus.COMPLETED == "COMPLETED"

    def test_task_priority_values(self):
        """Test that TaskPriority enum has expected values."""
        assert TaskPriority.HIGH == "HIGH"
        assert TaskPriority.MEDIUM == "MEDIUM"
        assert TaskPriority.LOW == "LOW"

    def test_task_category_values(self):
        """Test that TaskCategory enum has expected values."""
        assert TaskCategory.IT_SETUP == "IT_SETUP"
        assert TaskCategory.HR_PAPERWORK == "HR_PAPERWORK"
        assert TaskCategory.BENEFITS_ENROLLMENT == "BENEFITS_ENROLLMENT"
        assert TaskCategory.TRAINING == "TRAINING"
        assert TaskCategory.GENERAL == "GENERAL"
