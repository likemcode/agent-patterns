"""
Unified LLM client wrapper for OpenAI and Anthropic APIs.

Handles retries, token counting, cost tracking, and provides a consistent
interface regardless of which provider you're using. I got tired of writing
provider-specific code everywhere, so this abstracts it all away.

Usage:
    client = LLMClient(provider="openai", model="gpt-4o")
    response = client.chat("What is 2+2?")

    # Or with message history
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "What's the weather like?"},
    ]
    response = client.chat_messages(messages, system="You are a helpful assistant.")
"""

import os
import time
import logging
from typing import Optional
from dataclasses import dataclass, field

import tiktoken

logger = logging.getLogger(__name__)


# ── Cost per 1K tokens (as of early 2026, approximate) ───────────────────────
COST_TABLE = {
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-5-haiku-20241022": {"input": 0.0008, "output": 0.004},
    "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
    "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
}


@dataclass
class UsageStats:
    """Tracks cumulative token usage and costs across calls."""

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    call_count: int = 0
    _call_history: list = field(default_factory=list)

    def record(self, input_tokens: int, output_tokens: int, model: str):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.call_count += 1

        cost = self._calculate_cost(input_tokens, output_tokens, model)
        self.total_cost += cost

        self._call_history.append({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "model": model,
            "timestamp": time.time(),
        })

    def _calculate_cost(self, input_tokens: int, output_tokens: int, model: str) -> float:
        if model not in COST_TABLE:
            logger.warning(f"Unknown model '{model}' for cost calculation, using 0")
            return 0.0
        rates = COST_TABLE[model]
        return (input_tokens / 1000 * rates["input"]) + (output_tokens / 1000 * rates["output"])

    def summary(self) -> str:
        return (
            f"Calls: {self.call_count} | "
            f"Tokens: {self.total_input_tokens} in / {self.total_output_tokens} out | "
            f"Cost: ${self.total_cost:.4f}"
        )


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """
    Count tokens for a string. Uses tiktoken for OpenAI models.
    For Anthropic models, we approximate using the cl100k_base tokenizer
    which is close enough for cost estimation purposes.
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback for Anthropic or unknown models
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


class LLMClient:
    """
    Unified client for OpenAI and Anthropic LLMs.

    Supports:
    - Simple string-in/string-out chat
    - Full message history with system prompts
    - Function/tool calling (for tool_use pattern)
    - Automatic retries with exponential backoff
    - Token counting and cost tracking
    """

    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ):
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.usage = UsageStats()

        if self.provider == "openai":
            self.model = model or "gpt-4o"
            self._init_openai()
        elif self.provider == "anthropic":
            self.model = model or "claude-sonnet-4-20250514"
            self._init_anthropic()
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'anthropic'.")

    def _init_openai(self):
        """Initialize the OpenAI client."""
        import openai

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set")
        self.client = openai.OpenAI(api_key=api_key)

    def _init_anthropic(self):
        """Initialize the Anthropic client."""
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set")
        self.client = anthropic.Anthropic(api_key=api_key)

    def chat(self, prompt: str, system: str = "You are a helpful assistant.") -> str:
        """Simple string prompt -> string response."""
        messages = [{"role": "user", "content": prompt}]
        return self.chat_messages(messages, system=system)

    def chat_messages(
        self,
        messages: list[dict],
        system: str = "You are a helpful assistant.",
        tools: Optional[list[dict]] = None,
        max_tokens: int = 4096,
    ) -> str | dict:
        """
        Send a list of messages and get a response.

        If tools are provided and the model wants to call a tool, returns a dict
        with tool_call info instead of a string. This lets the caller handle tool
        execution in their own loop.
        """
        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    return self._call_openai(messages, system, tools, max_tokens)
                else:
                    return self._call_anthropic(messages, system, tools, max_tokens)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    logger.error(f"All {self.max_retries} attempts failed: {e}")
                    raise

                delay = self.base_delay * (2 ** attempt)
                logger.warning(
                    f"Attempt {attempt + 1} failed ({e}), retrying in {delay}s..."
                )
                time.sleep(delay)

    def _call_openai(
        self, messages: list[dict], system: str, tools: Optional[list[dict]], max_tokens: int
    ) -> str | dict:
        """Make an OpenAI API call."""
        full_messages = [{"role": "system", "content": system}] + messages

        kwargs = {
            "model": self.model,
            "messages": full_messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message

        # Track usage
        if response.usage:
            self.usage.record(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                self.model,
            )

        # Check if the model wants to call a tool
        if message.tool_calls:
            import json

            tool_call = message.tool_calls[0]
            return {
                "type": "tool_call",
                "tool_name": tool_call.function.name,
                "tool_args": json.loads(tool_call.function.arguments),
                "tool_call_id": tool_call.id,
                "raw_message": message,
            }

        return message.content

    def _call_anthropic(
        self, messages: list[dict], system: str, tools: Optional[list[dict]], max_tokens: int
    ) -> str | dict:
        """Make an Anthropic API call."""
        kwargs = {
            "model": self.model,
            "messages": messages,
            "system": system,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            # Convert OpenAI tool format to Anthropic format
            kwargs["tools"] = self._convert_tools_to_anthropic(tools)

        response = self.client.messages.create(**kwargs)

        # Track usage
        self.usage.record(
            response.usage.input_tokens,
            response.usage.output_tokens,
            self.model,
        )

        # Check for tool use
        for block in response.content:
            if block.type == "tool_use":
                return {
                    "type": "tool_call",
                    "tool_name": block.name,
                    "tool_args": block.input,
                    "tool_call_id": block.id,
                    "raw_message": response,
                }

        # Return text content
        text_blocks = [b.text for b in response.content if b.type == "text"]
        return "\n".join(text_blocks)

    def _convert_tools_to_anthropic(self, openai_tools: list[dict]) -> list[dict]:
        """Convert OpenAI-style tool definitions to Anthropic format."""
        anthropic_tools = []
        for tool in openai_tools:
            func = tool.get("function", tool)
            anthropic_tools.append({
                "name": func["name"],
                "description": func.get("description", ""),
                "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
            })
        return anthropic_tools

    def get_usage_summary(self) -> str:
        """Get a human-readable summary of token usage and costs."""
        return self.usage.summary()
# updated: 2026-01-06
# updated: 2026-04-07b
