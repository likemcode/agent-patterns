"""
Tool-use agent using native function/tool calling.

Instead of parsing Thought/Action text like ReAct, this agent uses the LLM
provider's built-in function calling mechanism. The model was specifically
fine-tuned to produce structured tool calls, which makes this approach much
more reliable than manual JSON parsing.

I started with manual JSON parsing in my early experiments and the success
rate was around 85%. Switching to native function calling brought it to
essentially 100%. The tradeoff is less visibility into the model's reasoning.
"""

import json
import logging
from typing import Optional
from dataclasses import dataclass, field

from utils.llm import LLMClient
from utils.tools import ToolRegistry, create_default_registry

logger = logging.getLogger(__name__)


TOOL_AGENT_SYSTEM = """You are a helpful assistant. Use the provided tools to answer the user's question.

When you need information or need to perform a calculation, call the appropriate tool.
When you have enough information to answer, respond directly with your answer.

Be concise and accurate. If a tool returns an error, explain what went wrong."""


@dataclass
class ToolCall:
    """Record of a single tool invocation."""
    tool_name: str
    tool_args: dict
    result: str
    tool_call_id: str = ""


class ToolAgent:
    """
    Agent that uses native function calling to invoke tools.

    This is more reliable than ReAct-style text parsing because the LLM
    provider handles the structured output generation. The model has been
    fine-tuned to produce valid JSON for tool arguments.

    Args:
        llm: An LLMClient instance.
        tools: A ToolRegistry with available tools.
        max_tool_calls: Maximum number of tool calls before forcing a response.
        verbose: Whether to log tool calls to stdout.
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        tools: Optional[ToolRegistry] = None,
        max_tool_calls: int = 10,
        verbose: bool = False,
    ):
        self.llm = llm or LLMClient(provider="openai")
        self.tools = tools or create_default_registry()
        self.max_tool_calls = max_tool_calls
        self.verbose = verbose
        self.call_history: list[ToolCall] = []

    def run(self, question: str) -> str:
        """
        Run the tool-calling loop and return the final response.

        The loop continues as long as the LLM wants to call tools,
        up to max_tool_calls.
        """
        self.call_history = []
        messages: list[dict] = [{"role": "user", "content": question}]
        openai_tools = self.tools.to_openai_tools()

        for call_num in range(self.max_tool_calls):
            response = self.llm.chat_messages(
                messages,
                system=TOOL_AGENT_SYSTEM,
                tools=openai_tools,
            )

            # If the response is a plain string, the model is done
            if isinstance(response, str):
                return response

            # The model wants to call a tool
            tool_name = response["tool_name"]
            tool_args = response["tool_args"]
            tool_call_id = response.get("tool_call_id", f"call_{call_num}")

            logger.info(f"Tool call #{call_num + 1}: {tool_name}({tool_args})")
            if self.verbose:
                print(f"  [Tool] {tool_name}({json.dumps(tool_args, indent=2)})")

            # Execute the tool
            result = self.tools.execute(tool_name, **tool_args)

            if self.verbose:
                print(f"  [Result] {result[:200]}{'...' if len(result) > 200 else ''}")

            # Record the call
            self.call_history.append(ToolCall(
                tool_name=tool_name,
                tool_args=tool_args,
                result=result,
                tool_call_id=tool_call_id,
            ))

            # Add the assistant's tool call and the tool result to messages
            # Format depends on the provider, but we use OpenAI-style here
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(tool_args),
                    },
                }],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            })

        # If we exhausted tool calls, ask the model to wrap up
        messages.append({
            "role": "user",
            "content": "Please provide your final answer based on the information gathered so far.",
        })
        final_response = self.llm.chat_messages(messages, system=TOOL_AGENT_SYSTEM)
        if isinstance(final_response, str):
            return final_response
        return "Unable to produce a final answer after maximum tool calls."

    def get_call_history(self) -> list[dict]:
        """Return the tool call history as a list of dicts."""
        return [
            {
                "tool": call.tool_name,
                "args": call.tool_args,
                "result": call.result,
            }
            for call in self.call_history
        ]

    def get_total_calls(self) -> int:
        """Return the number of tool calls made in the last run."""
        return len(self.call_history)
# updated: 2025-05-08
# updated: 2025-12-05a
# updated: 2026-01-13b
