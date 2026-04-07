"""
Tool definitions for agent patterns.

Each tool has:
- A name and description (used in prompts / function schemas)
- A parameter schema (JSON Schema format, for validation and API calls)
- An execute function that actually runs the tool

The ToolRegistry lets you register tools and look them up by name, generate
prompt descriptions, or export to OpenAI function-calling format.
"""

import io
import sys
import math
import json
import logging
import traceback
from typing import Any, Callable, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    """A single tool that an agent can use."""

    name: str
    description: str
    parameters: dict  # JSON Schema
    execute_fn: Callable[..., str]
    examples: list[str] = field(default_factory=list)

    def execute(self, **kwargs) -> str:
        """Run the tool with the given arguments. Always returns a string."""
        try:
            result = self.execute_fn(**kwargs)
            return str(result)
        except Exception as e:
            error_msg = f"Tool '{self.name}' failed: {type(e).__name__}: {e}"
            logger.error(error_msg)
            return error_msg

    def to_openai_schema(self) -> dict:
        """Export as an OpenAI function-calling tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_prompt_string(self) -> str:
        """Format this tool for inclusion in a text prompt (used by ReAct)."""
        params = self.parameters.get("properties", {})
        param_strs = []
        for pname, pdef in params.items():
            required = pname in self.parameters.get("required", [])
            req_str = " (required)" if required else " (optional)"
            param_strs.append(f"    - {pname}: {pdef.get('description', pdef.get('type', 'any'))}{req_str}")

        params_block = "\n".join(param_strs) if param_strs else "    (no parameters)"
        return f"  {self.name}: {self.description}\n  Parameters:\n{params_block}"


class ToolRegistry:
    """Registry of available tools."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        """Add a tool to the registry."""
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def get(self, name: str) -> Optional[Tool]:
        """Look up a tool by name."""
        return self._tools.get(name)

    def execute(self, name: str, **kwargs) -> str:
        """Execute a tool by name. Returns error string if tool not found."""
        tool = self.get(name)
        if not tool:
            available = ", ".join(self._tools.keys())
            return f"Unknown tool '{name}'. Available tools: {available}"
        return tool.execute(**kwargs)

    def to_openai_tools(self) -> list[dict]:
        """Export all tools in OpenAI function-calling format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def to_prompt_string(self) -> str:
        """Format all tools for inclusion in a text prompt."""
        lines = ["Available tools:"]
        for tool in self._tools.values():
            lines.append(tool.to_prompt_string())
        return "\n".join(lines)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


# ── Built-in Tool Implementations ────────────────────────────────────────────


def _web_search(query: str, num_results: int = 5) -> str:
    """
    Simulate a web search. In production, you'd plug in a real search API
    (Serper, Tavily, Brave, etc). This returns a placeholder so the agent
    loop can be tested without an API key.
    """
    # In a real implementation, you'd call a search API here.
    # For now, return a structured placeholder that the agent can work with.
    logger.info(f"Web search: '{query}' (top {num_results})")
    return (
        f"[Web search results for '{query}']\n"
        f"1. Result about {query} — snippet with key information...\n"
        f"2. Wikipedia article on {query} — detailed overview...\n"
        f"3. Recent news about {query} — latest developments...\n"
        f"(Showing top {num_results} results. In production, this calls a real search API.)"
    )


def _calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Supports basic arithmetic, powers, trig, logarithms, etc.
    """
    # Allow only safe math operations
    allowed_names = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "int": int,
        "float": float,
        # Math module functions
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "exp": math.exp,
        "pi": math.pi,
        "e": math.e,
        "ceil": math.ceil,
        "floor": math.floor,
        "factorial": math.factorial,
    }

    try:
        # Basic safety check — no dunders, no imports
        if any(banned in expression for banned in ["__", "import", "exec", "eval", "open", "os."]):
            return "Error: Expression contains forbidden operations."

        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error evaluating '{expression}': {type(e).__name__}: {e}"


def _file_reader(file_path: str, max_lines: int = 100) -> str:
    """
    Read a file and return its contents.
    Limits output to max_lines to avoid blowing up context windows.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        total = len(lines)
        if total > max_lines:
            content = "".join(lines[:max_lines])
            return f"{content}\n... ({total - max_lines} more lines truncated)"
        return "".join(lines)
    except FileNotFoundError:
        return f"Error: File '{file_path}' not found."
    except PermissionError:
        return f"Error: Permission denied reading '{file_path}'."
    except UnicodeDecodeError:
        return f"Error: File '{file_path}' is not a valid text file."
    except Exception as e:
        return f"Error reading '{file_path}': {type(e).__name__}: {e}"


def _python_executor(code: str, timeout_seconds: int = 10) -> str:
    """
    Execute a Python code snippet and capture its stdout output.

    This is intentionally sandboxed — no file I/O, no network, no imports
    beyond the standard library basics. In production you'd want a proper
    sandbox (Docker, E2B, etc).
    """
    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured = io.StringIO()

    # Restricted builtins for safety
    safe_builtins = {
        "print": print,
        "range": range,
        "len": len,
        "int": int,
        "float": float,
        "str": str,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "bool": bool,
        "sorted": sorted,
        "reversed": reversed,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "isinstance": isinstance,
        "type": type,
        "True": True,
        "False": False,
        "None": None,
    }

    try:
        exec(code, {"__builtins__": safe_builtins, "math": math})
        output = captured.getvalue()
        if not output:
            return "(Code executed successfully with no output)"
        return output.strip()
    except Exception as e:
        tb = traceback.format_exc()
        return f"Error executing code:\n{tb}"
    finally:
        sys.stdout = old_stdout


# ── Tool Definitions ─────────────────────────────────────────────────────────

web_search_tool = Tool(
    name="web_search",
    description="Search the web for information on a topic. Returns a list of relevant results.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query",
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return (default 5)",
            },
        },
        "required": ["query"],
    },
    execute_fn=_web_search,
    examples=["web_search(query='Python async best practices')"],
)

calculator_tool = Tool(
    name="calculator",
    description="Evaluate a mathematical expression. Supports arithmetic, trig, logarithms, etc.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The math expression to evaluate, e.g. 'sqrt(144) + 3**2'",
            },
        },
        "required": ["expression"],
    },
    execute_fn=_calculator,
    examples=["calculator(expression='2**10')", "calculator(expression='log(100)')"],
)

file_reader_tool = Tool(
    name="file_reader",
    description="Read the contents of a file. Returns the text content, truncated if very long.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to read",
            },
            "max_lines": {
                "type": "integer",
                "description": "Maximum number of lines to return (default 100)",
            },
        },
        "required": ["file_path"],
    },
    execute_fn=_file_reader,
    examples=["file_reader(file_path='src/main.py')"],
)

python_executor_tool = Tool(
    name="python_executor",
    description="Execute a Python code snippet and return the stdout output. Use print() to see results.",
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute",
            },
        },
        "required": ["code"],
    },
    execute_fn=_python_executor,
    examples=["python_executor(code='for i in range(5): print(i)')"],
)


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry with all the built-in tools."""
    registry = ToolRegistry()
    registry.register(web_search_tool)
    registry.register(calculator_tool)
    registry.register(file_reader_tool)
    registry.register(python_executor_tool)
    return registry
# updated: 2025-05-15
# updated: 2025-05-27
# updated: 2025-05-30
# updated: 2025-11-28
# updated: 2026-01-09
# updated: 2026-04-07a
