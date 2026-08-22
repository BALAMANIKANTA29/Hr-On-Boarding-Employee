"""
LLM Agent with tool calling capabilities.
"""
import json
from typing import List, Optional, Tuple

from openai import AsyncOpenAI

from backend.config import config
from backend.agent.tools import ToolExecutor
from backend.agent.prompts import SYSTEM_PROMPT, format_conversation_history
from backend.logging_config import get_logger

logger = get_logger(__name__)


class Agent:
    """LLM Agent with native tool calling."""

    def __init__(self, tool_executor: ToolExecutor):
        kwargs = {"api_key": config.llm.api_key}
        if config.llm.base_url:
            kwargs["base_url"] = config.llm.base_url
        self.client = AsyncOpenAI(**kwargs)
        self.tool_executor = tool_executor
        self.model = config.llm.model
        self.temperature = config.llm.temperature
        self.max_tokens = config.llm.max_tokens
        self.max_tool_iterations = 5

    async def chat(
        self,
        message: str,
        conversation_history: List[dict],
        conversation_id: str,
    ) -> Tuple[str, List[dict], Optional[List[dict]]]:
        """
        Process a chat message and return the response.

        Returns:
            Tuple of (response_text, sources, tool_calls_made)
        """
        logger.info("Processing chat message", conversation_id=conversation_id)

        # Prepare messages
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *format_conversation_history(conversation_history),
            {"role": "user", "content": message},
        ]

        # Get tool definitions
        tools = self.tool_executor.get_tool_definitions()

        # Make initial API call
        response = await self._call_llm(messages, tools)

        # Handle tool calls
        sources = []
        tool_calls_made = []

        iteration = 0
        while response.get("tool_calls") and iteration < self.max_tool_iterations:
            iteration += 1
            logger.debug("Processing tool calls", iteration=iteration)

            # Add assistant message to conversation
            messages.append(response)

            # Execute each tool call
            for tool_call in response["tool_calls"]:
                function = tool_call["function"]
                tool_name = function["name"]
                arguments = json.loads(function["arguments"])

                tool_calls_made.append({
                    "tool": tool_name,
                    "arguments": arguments,
                })

                # Execute the tool
                result = await self.tool_executor.execute_tool(tool_name, arguments)

                # Extract sources from search results
                if tool_name == "search_documents" and result != "NO_RELEVANT_DOCUMENTS_FOUND":
                    sources = self._extract_sources(result)

                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                })

            # Get next response
            response = await self._call_llm(messages, tools)

        # Extract final response
        final_response = response.get("content", "I apologize, but I couldn't process your request.")

        logger.info(
            "Chat processed",
            conversation_id=conversation_id,
            response_length=len(final_response),
            tools_used=len(tool_calls_made),
            sources_found=len(sources)
        )

        return final_response, sources, tool_calls_made if tool_calls_made else None

    async def _call_llm(
        self,
        messages: List[dict],
        tools: List[dict],
    ) -> dict:
        """Make an API call to the LLM."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            return response.choices[0].message.model_dump(exclude_none=True)

        except Exception as e:
            logger.error("LLM API call failed", error=str(e))
            return {"content": "I'm sorry, I encountered an error processing your request. Please try again."}

    def _extract_sources(self, search_result: str) -> List[dict]:
        """Extract source information from search results."""
        sources = []

        for chunk in search_result.split("\n---\n"):
            lines = chunk.strip().split("\n")
            if lines and lines[0].startswith("Source:"):
                source_name = lines[0].replace("Source:", "").strip()
                content = "\n".join(lines[1:]).replace("Content:", "").strip()

                # Avoid duplicates
                if not any(s["name"] == source_name for s in sources):
                    sources.append({
                        "name": source_name,
                        "excerpt": content[:200] + "..." if len(content) > 200 else content,
                    })

        return sources
