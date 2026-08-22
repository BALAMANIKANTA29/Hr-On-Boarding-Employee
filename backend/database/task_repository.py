"""
Task repository with async CRUD operations.
"""
from datetime import datetime
from typing import List, Optional

from sqlalchemy import select, and_, func
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.models import Task, TaskStatus, TaskPriority, TaskCategory
from backend.logging_config import get_logger

logger = get_logger(__name__)


class TaskRepository:
    """Repository for task CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_task(
        self,
        title: str,
        priority: str = "MEDIUM",
        category: str = "GENERAL",
        description: Optional[str] = None,
        due_date: Optional[datetime] = None,
        source_document: Optional[str] = None,
    ) -> Task:
        """Create a new task."""
        logger.info(
            "Creating task",
            title=title,
            priority=priority,
            category=category
        )

        task = Task(
            title=title,
            description=description,
            status=TaskStatus.PENDING,
            priority=TaskPriority(priority),
            category=TaskCategory(category),
            due_date=due_date,
            source_document=source_document,
            is_completed=False,
        )

        self.session.add(task)
        await self.session.commit()
        await self.session.refresh(task)

        logger.info("Task created successfully", task_id=task.id)
        return task

    async def get_task(self, task_id: int) -> Optional[Task]:
        """Get a task by ID."""
        result = await self.session.execute(
            select(Task).where(Task.id == task_id)
        )
        return result.scalar_one_or_none()

    async def list_tasks(
        self,
        status: Optional[str] = None,
        category: Optional[str] = None,
        priority: Optional[str] = None,
        include_completed: bool = True,
    ) -> List[Task]:
        """List tasks with optional filters."""
        query = select(Task)

        conditions = []

        if status:
            conditions.append(Task.status == TaskStatus(status))

        if not include_completed:
            conditions.append(Task.is_completed == False)

        if category:
            conditions.append(Task.category == TaskCategory(category))

        if priority:
            conditions.append(Task.priority == TaskPriority(priority))

        if conditions:
            query = query.where(and_(*conditions))

        query = query.order_by(
            Task.is_completed.asc(),
            Task.priority.desc(),
            Task.created_at.desc()
        )

        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def update_task_status(
        self,
        task_id: int,
        status: str
    ) -> Optional[Task]:
        """Update task status."""
        logger.info("Updating task status", task_id=task_id, new_status=status)

        task = await self.get_task(task_id)
        if not task:
            logger.warning("Task not found", task_id=task_id)
            return None

        task.status = TaskStatus(status)
        task.is_completed = (status == "COMPLETED")
        task.updated_at = datetime.utcnow()

        await self.session.commit()
        await self.session.refresh(task)

        logger.info("Task status updated", task_id=task_id, status=status)
        return task

    async def update_task(
        self,
        task_id: int,
        title: Optional[str] = None,
        description: Optional[str] = None,
        priority: Optional[str] = None,
        category: Optional[str] = None,
        due_date: Optional[datetime] = None,
    ) -> Optional[Task]:
        """Update task fields."""
        logger.info("Updating task", task_id=task_id)

        task = await self.get_task(task_id)
        if not task:
            logger.warning("Task not found", task_id=task_id)
            return None

        if title is not None:
            task.title = title
        if description is not None:
            task.description = description
        if priority is not None:
            task.priority = TaskPriority(priority)
        if category is not None:
            task.category = TaskCategory(category)
        if due_date is not None:
            task.due_date = due_date

        task.updated_at = datetime.utcnow()

        await self.session.commit()
        await self.session.refresh(task)

        logger.info("Task updated", task_id=task_id)
        return task

    async def delete_task(self, task_id: int) -> bool:
        """Delete a task."""
        logger.info("Deleting task", task_id=task_id)

        task = await self.get_task(task_id)
        if not task:
            return False

        await self.session.delete(task)
        await self.session.commit()

        logger.info("Task deleted", task_id=task_id)
        return True

    async def get_pending_tasks(self) -> List[Task]:
        """Get all pending tasks."""
        return await self.list_tasks(status="PENDING")

    async def get_completed_tasks(self) -> List[Task]:
        """Get all completed tasks."""
        return await self.list_tasks(status="COMPLETED")

    async def complete_task(self, task_id: int) -> Optional[Task]:
        """Mark a task as completed."""
        return await self.update_task_status(task_id, "COMPLETED")

    async def count_tasks_by_status(self) -> dict:
        """Count tasks grouped by status."""
        result = await self.session.execute(
            select(Task.status, func.count(Task.id))
            .group_by(Task.status)
        )

        return {status.value: count for status, count in result.all()}
