"""
Tool definitions for the LLM agent.
"""
import json
from datetime import datetime, timedelta
from typing import List

from backend.database.task_repository import TaskRepository
from backend.rag.retriever import hybrid_retriever
from backend.config import config
from backend.logging_config import get_logger

logger = get_logger(__name__)


class ToolExecutor:
    """Execute agent tools."""

    def __init__(self, task_repo: TaskRepository):
        self.task_repo = task_repo

    def get_tool_definitions(self) -> List[dict]:
        """Get OpenAI function calling tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "description": "Search HR documents for information about policies, benefits, IT setup, leave, and other onboarding topics. Use this when the user asks questions about company policies or procedures.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to find relevant information in HR documents."
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "create_task",
                    "description": "Create a new onboarding task for the employee. Use this when the user wants to add something to their to-do list or tasks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "A clear, concise title for the task (e.g., 'Set up VPN access')"
                            },
                            "priority": {
                                "type": "string",
                                "enum": ["HIGH", "MEDIUM", "LOW"],
                                "description": "Task priority level. Use HIGH for urgent/required tasks, MEDIUM for standard tasks, LOW for optional tasks."
                            },
                            "category": {
                                "type": "string",
                                "enum": config.task.categories,
                                "description": "Task category. IT_SETUP for technical setup, HR_PAPERWORK for forms/documents, BENEFITS_ENROLLMENT for benefits, TRAINING for training modules, GENERAL for other tasks."
                            },
                            "description": {
                                "type": "string",
                                "description": "Optional detailed description of the task"
                            },
                            "due_days": {
                                "type": "integer",
                                "description": "Optional number of days from now when the task is due"
                            },
                            "source_document": {
                                "type": "string",
                                "description": "Optional source document name if the task came from an HR document"
                            }
                        },
                        "required": ["title"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_tasks",
                    "description": "List the employee's onboarding tasks. Use this when the user asks about their tasks, to-do list, or what they need to do.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": ["PENDING", "IN_PROGRESS", "COMPLETED"],
                                "description": "Filter by task status. If not specified, returns all tasks."
                            },
                            "category": {
                                "type": "string",
                                "enum": config.task.categories,
                                "description": "Filter by task category"
                            }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "update_task_status",
                    "description": "Update the status of an existing task. Use this when the user says they've completed a task, started working on it, or wants to change a task's status.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_id": {
                                "type": "integer",
                                "description": "The ID of the task to update"
                            },
                            "status": {
                                "type": "string",
                                "enum": ["PENDING", "IN_PROGRESS", "COMPLETED"],
                                "description": "The new status for the task"
                            }
                        },
                        "required": ["task_id", "status"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_task_summary",
                    "description": "Get a summary of all tasks including counts by status. Use this when the user wants a quick overview of their onboarding progress.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            }
        ]

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict,
    ) -> str:
        """Execute a tool and return the result as a string."""
        logger.info("Executing tool", tool=tool_name, args=arguments)

        try:
            if tool_name == "search_documents":
                result = await self._search_documents(arguments["query"])
            elif tool_name == "create_task":
                result = await self._create_task(arguments)
            elif tool_name == "list_tasks":
                result = await self._list_tasks(arguments)
            elif tool_name == "update_task_status":
                result = await self._update_task_status(arguments)
            elif tool_name == "get_task_summary":
                result = await self._get_task_summary()
            else:
                result = f"Unknown tool: {tool_name}"

            logger.info("Tool executed", tool=tool_name, success=True)
            return result

        except Exception as e:
            logger.error("Tool execution failed", tool=tool_name, error=str(e))
            return f"Error executing {tool_name}: {str(e)}"

    async def _search_documents(self, query: str) -> str:
        """Search documents and format results."""
        documents, has_evidence = hybrid_retriever.retrieve(query)

        if not has_evidence:
            return "NO_RELEVANT_DOCUMENTS_FOUND"

        results = []
        for doc in documents:
            source = doc["metadata"].get("source", "Unknown")
            content = doc["content"]
            results.append(f"Source: {source}\nContent: {content}")

        return "\n\n---\n\n".join(results)

    async def _create_task(self, args: dict) -> str:
        """Create a new task."""
        due_date = None
        if "due_days" in args and args["due_days"]:
            due_date = datetime.now() + timedelta(days=args["due_days"])

        task = await self.task_repo.create_task(
            title=args["title"],
            priority=args.get("priority", "MEDIUM"),
            category=args.get("category", "GENERAL"),
            description=args.get("description"),
            due_date=due_date,
            source_document=args.get("source_document"),
        )

        return json.dumps(task.to_dict())

    async def _list_tasks(self, args: dict) -> str:
        """List tasks with optional filters."""
        tasks = await self.task_repo.list_tasks(
            status=args.get("status"),
            category=args.get("category"),
            include_completed=True,
        )

        if not tasks:
            return "No tasks found."

        task_list = [task.to_dict() for task in tasks]
        return json.dumps(task_list)

    async def _update_task_status(self, args: dict) -> str:
        """Update task status."""
        task = await self.task_repo.update_task_status(
            task_id=args["task_id"],
            status=args["status"],
        )

        if not task:
            return f"Task with ID {args['task_id']} not found."

        return json.dumps(task.to_dict())

    async def _get_task_summary(self) -> str:
        """Get task summary."""
        counts = await self.task_repo.count_tasks_by_status()
        pending = await self.task_repo.list_tasks(status="PENDING")

        summary = {
            "counts": counts,
            "pending_tasks": [t.to_dict() for t in pending[:5]],  # Top 5 pending
        }

        return json.dumps(summary)
