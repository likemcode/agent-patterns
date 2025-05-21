"""
Tests for utils/tools.py — Tool, ToolRegistry, and built-in tool functions.

Covers each built-in tool (calculator, web_search, file_reader, python_executor)
with happy paths and edge cases. Also tests ToolRegistry lookup and execution.
"""

import os
import math
import tempfile
import pytest

from utils.tools import (
    Tool,
    ToolRegistry,
    create_default_registry,
    _calculator,
    _web_search,
    _file_reader,
    _python_executor,
)


# ── Calculator Tests ──────────────────────────────────────────────────────────


class TestCalculator:
    def test_basic_arithmetic(self):
        assert "= 7" in _calculator("3 + 4")

    def test_floating_point(self):
        result = _calculator("1 / 3")
        assert "0.333" in result

    def test_powers(self):
        assert "= 1024" in _calculator("2**10")

    def test_sqrt(self):
        assert "= 12.0" in _calculator("sqrt(144)")

    def test_trig(self):
        result = _calculator("sin(0)")
        assert "= 0" in result

    def test_pi_constant(self):
        result = _calculator("pi")
        assert "3.14" in result

    def test_division_by_zero(self):
        result = _calculator("1 / 0")
        assert "Division by zero" in result

    def test_forbidden_dunder(self):
        result = _calculator("__import__('os').listdir()")
        assert "forbidden" in result.lower()

    def test_forbidden_import(self):
        result = _calculator("import os")
        assert "forbidden" in result.lower() or "Error" in result

    def test_invalid_expression(self):
        result = _calculator("this is not math")
        assert "Error" in result

    def test_complex_expression(self):
        result = _calculator("floor(3.7) + ceil(2.1)")
        assert "= 6" in result


# ── Web Search Tests ──────────────────────────────────────────────────────────


class TestWebSearch:
    def test_returns_results_string(self):
        result = _web_search("Python async")
        assert "Python async" in result
        assert "search results" in result.lower()

    def test_num_results_param(self):
        result = _web_search("test query", num_results=3)
        assert "top 3" in result

    def test_default_num_results(self):
        result = _web_search("default query")
        assert "top 5" in result


# ── File Reader Tests ─────────────────────────────────────────────────────────


class TestFileReader:
    def test_reads_existing_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("line 1\nline 2\nline 3\n")
        result = _file_reader(str(f))
        assert "line 1" in result
        assert "line 3" in result

    def test_file_not_found(self):
        result = _file_reader("/nonexistent/path/file.txt")
        assert "not found" in result.lower()

    def test_truncation(self, tmp_path):
        f = tmp_path / "big.txt"
        f.write_text("\n".join(f"line {i}" for i in range(200)))
        result = _file_reader(str(f), max_lines=10)
        assert "truncated" in result.lower()
        assert "line 0" in result

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        result = _file_reader(str(f))
        assert result == ""


# ── Python Executor Tests ────────────────────────────────────────────────────


class TestPythonExecutor:
    def test_simple_print(self):
        result = _python_executor("print('hello')")
        assert "hello" in result

    def test_no_output(self):
        result = _python_executor("x = 42")
        assert "no output" in result.lower()

    def test_syntax_error(self):
        result = _python_executor("def broken(")
        assert "Error" in result


# ── ToolRegistry Tests ───────────────────────────────────────────────────────


class TestToolRegistry:
    def test_register_and_get(self):
        registry = ToolRegistry()
        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {}},
            execute_fn=lambda: "ok",
        )
        registry.register(tool)
        assert registry.get("test_tool") is tool

    def test_execute_unknown_tool(self):
        registry = ToolRegistry()
        result = registry.execute("nonexistent")
        assert "Unknown tool" in result

    def test_tool_names(self):
        registry = create_default_registry()
        names = registry.tool_names
        assert "calculator" in names
        assert "web_search" in names
        assert "file_reader" in names

    def test_to_openai_tools_format(self):
        registry = create_default_registry()
        tools = registry.to_openai_tools()
        assert isinstance(tools, list)
        assert len(tools) >= 3
        assert tools[0]["type"] == "function"
        assert "name" in tools[0]["function"]

    def test_to_prompt_string(self):
        registry = create_default_registry()
        prompt = registry.to_prompt_string()
        assert "calculator" in prompt
        assert "web_search" in prompt

    def test_tool_execute_catches_exceptions(self):
        def bad_fn(**kwargs):
            raise ValueError("boom")

        tool = Tool(
            name="bad",
            description="breaks",
            parameters={"type": "object", "properties": {}},
            execute_fn=bad_fn,
        )
        result = tool.execute()
        assert "failed" in result.lower()
        assert "boom" in result
# updated: 2025-05-21
