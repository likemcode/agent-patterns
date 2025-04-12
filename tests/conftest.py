"""
Shared pytest fixtures for testing agent patterns.

These fixtures provide mock LLM clients and tool registries so tests
can run without real API calls. The mock LLM returns canned responses
based on the prompt content, which lets us test agent logic in isolation.
"""

import json
import pytest
from typing import Optional
from unittest.mock import MagicMock

from utils.tools import Tool, ToolRegistry


class MockLLMClient:
    """
    Mock LLM client that returns predetermined responses.

    Set up responses with add_response(). The mock matches prompts by
    checking if any of the registered trigger strings appear in the
    message content. Falls back to default_response if no match.
    """

    def __init__(self, default_response: str = "I don't know."):
        self.default_response = default_response
        self.responses: list[tuple[str, str]] = []  # (trigger, response)
        self.call_log: list[dict] = []
        self.call_count = 0

    def add_response(self, trigger: str, response: str):
        """Add a canned response. If trigger appears in the prompt, return response."""
        self.responses.append((trigger, response))

    def add_sequential_responses(self, responses: list[str]):
        """Add responses that will be returned in order regardless of prompt."""
        self._sequential = list(responses)
        self._seq_index = 0

    def chat(self, prompt: str, system: str = "") -> str:
        """Mock chat — returns matched response or default."""
        self.call_count += 1
        self.call_log.append({"prompt": prompt, "system": system})

        # Check for sequential responses first
        if hasattr(self, "_sequential") and self._seq_index < len(self._sequential):
            resp = self._sequential[self._seq_index]
            self._seq_index += 1
            return resp

        # Check trigger matches
        for trigger, response in self.responses:
            if trigger.lower() in prompt.lower():
                return response

        return self.default_response

    def chat_messages(
        self,
        messages: list[dict],
        system: str = "",
        tools: Optional[list[dict]] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Mock chat_messages — extracts content and delegates to chat()."""
        # Combine all message content for trigger matching
        combined = " ".join(
            msg.get("content", "") or "" for msg in messages if isinstance(msg.get("content"), str)
        )
        self.call_count += 1
        self.call_log.append({"messages": messages, "system": system})

        # Check sequential
        if hasattr(self, "_sequential") and self._seq_index < len(self._sequential):
            resp = self._sequential[self._seq_index]
            self._seq_index += 1
            return resp

        for trigger, response in self.responses:
            if trigger.lower() in combined.lower():
                return response

        return self.default_response

    def get_usage_summary(self) -> str:
        return f"Mock: {self.call_count} calls"


def _mock_search(query: str, num_results: int = 3) -> str:
    """Mock search that returns canned results."""
    return f"Search results for '{query}': Population of Tokyo is approximately 14 million."


def _mock_calculator(expression: str) -> str:
    """Mock calculator that evaluates simple expressions."""
    import math
    allowed = {"__builtins__": {}, "sqrt": math.sqrt, "pi": math.pi}
    try:
        result = eval(expression, allowed)
        return f"{expression} = {result}"
    except Exception:
        return f"Error evaluating: {expression}"


@pytest.fixture
def mock_llm():
    """Provide a MockLLMClient with no preset responses."""
    return MockLLMClient()


@pytest.fixture
def mock_llm_with_responses():
    """Factory fixture to create a MockLLMClient with custom responses."""
    def _factory(responses: list[tuple[str, str]], default: str = "I don't know."):
        client = MockLLMClient(default_response=default)
        for trigger, response in responses:
            client.add_response(trigger, response)
        return client
    return _factory


@pytest.fixture
def mock_tools():
    """Provide a ToolRegistry with mock tools."""
    registry = ToolRegistry()

    registry.register(Tool(
        name="web_search",
        description="Search the web",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
        execute_fn=_mock_search,
    ))

    registry.register(Tool(
        name="calculator",
        description="Evaluate math expressions",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression"},
            },
            "required": ["expression"],
        },
        execute_fn=_mock_calculator,
    ))

    return registry
