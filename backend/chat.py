"""
Chat service managing conversations and agent interactions.
"""
import uuid
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agent.agent import Agent
from backend.agent.tools import ToolExecutor
from backend.database.models import ConversationMessage
from backend.database.task_repository import TaskRepository
from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


class ChatService:
    """Manages chat conversations with the agent."""

    def __init__(self):
        self.conversations: Dict[str, List[dict]] = {}

    async def process_message(
        self,
        message: str,
        conversation_id: Optional[str],
        session: AsyncSession,
    ) -> dict:
        """
        Process a user message and return the response.

        Returns:
            dict with keys: response, sources, conversation_id, tasks_updated
        """
        # Get or create conversation ID
        if not conversation_id:
            conversation_id = str(uuid.uuid4())[:8]
            logger.info("Created new conversation", conversation_id=conversation_id)

        # Get conversation history
        history = await self._get_conversation_history(conversation_id, session)

        # Create task repo and tool executor with session
        task_repo = TaskRepository(session)
        tool_executor = ToolExecutor(task_repo)

        # Create agent for this request
        agent = Agent(tool_executor)

        # Process message
        response_text, sources, tool_calls = await agent.chat(
            message=message,
            conversation_history=history,
            conversation_id=conversation_id,
        )

        # Save messages to database
        await self._save_message(
            conversation_id=conversation_id,
            role="user",
            content=message,
            session=session,
        )
        await self._save_message(
            conversation_id=conversation_id,
            role="assistant",
            content=response_text,
            session=session,
        )

        # Determine if tasks were updated
        tasks_updated = False
        if tool_calls:
            tasks_updated = any(
                tc["tool"] in ["create_task", "update_task_status", "get_task_summary"]
                for tc in tool_calls
            )

        return {
            "response": response_text,
            "sources": sources,
            "conversation_id": conversation_id,
            "tasks_updated": tasks_updated,
        }

    async def _get_conversation_history(
        self,
        conversation_id: str,
        session: AsyncSession,
    ) -> List[dict]:
        """Get recent conversation history from database."""
        result = await session.execute(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at.desc())
            .limit(config.memory.max_turns)
        )

        messages = list(result.scalars().all())
        messages.reverse()  # Oldest first

        return [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

    async def _save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        session: AsyncSession,
    ) -> None:
        """Save a message to the database."""
        message = ConversationMessage(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )
        session.add(message)
        await session.commit()


# Global chat service instance
chat_service = ChatService()
