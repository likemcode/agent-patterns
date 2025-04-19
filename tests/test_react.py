"""
Tests for the ReAct agent pattern.

Uses MockLLMClient from conftest to simulate LLM responses without
real API calls. Tests cover the happy path (successful tool call),
error conditions (max iterations), and edge cases (malformed output).
"""

import pytest
from patterns.react.react_agent import ReActAgent, AgentStep


class TestReActAgentSuccessfulToolCall:
    """Test that the agent can complete a task using a tool."""

    def test_single_tool_call_and_final_answer(self, mock_llm, mock_tools):
        """Agent calls a tool, gets an observation, and produces a final answer."""
        mock_llm.add_sequential_responses([
            (
                "Thought: I need to calculate 2 + 2.\n"
                "Action: calculator\n"
                'Action Input: {"expression": "2 + 2"}'
            ),
            (
                "Thought: I now have enough information to answer.\n"
                "Final Answer: 2 + 2 = 4"
            ),
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("What is 2 + 2?")

        assert result == "2 + 2 = 4"
        assert len(agent.steps) == 2
        assert agent.steps[0].action == "calculator"
        assert agent.steps[1].is_final is True

    def test_multiple_tool_calls(self, mock_llm, mock_tools):
        """Agent chains multiple tool calls before producing a final answer."""
        mock_llm.add_sequential_responses([
            (
                "Thought: I need to search for Tokyo population.\n"
                "Action: web_search\n"
                'Action Input: {"query": "Tokyo population"}'
            ),
            (
                "Thought: Now I need to calculate something with that number.\n"
                "Action: calculator\n"
                'Action Input: {"expression": "14000000 * 2"}'
            ),
            (
                "Thought: I now have enough information to answer.\n"
                "Final Answer: Double the population of Tokyo is 28 million."
            ),
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("What is double the population of Tokyo?")

        assert "28 million" in result
        assert len(agent.steps) == 3
        assert agent.steps[0].action == "web_search"
        assert agent.steps[1].action == "calculator"

    def test_trajectory_output(self, mock_llm, mock_tools):
        """get_trajectory returns structured step data."""
        mock_llm.add_sequential_responses([
            "Thought: Let me think.\nFinal Answer: 42",
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools)
        agent.run("What is the meaning of life?")

        trajectory = agent.get_trajectory()
        assert len(trajectory) == 1
        assert trajectory[0]["step"] == 1
        assert trajectory[0]["final_answer"] == "42"


class TestReActAgentMaxIterations:
    """Test that the agent respects iteration limits."""

    def test_raises_on_max_iterations(self, mock_llm, mock_tools):
        """Agent raises RuntimeError when max_iterations is exceeded."""
        # The mock always returns a thought+action, never a final answer
        mock_llm.add_sequential_responses([
            (
                "Thought: I need more info.\n"
                "Action: web_search\n"
                'Action Input: {"query": "test"}'
            ),
        ] * 5)

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=3)

        with pytest.raises(RuntimeError, match="exceeded 3 iterations"):
            agent.run("This will loop forever")

    def test_max_iterations_records_steps(self, mock_llm, mock_tools):
        """All steps are recorded even when max_iterations is hit."""
        mock_llm.add_sequential_responses([
            "Thought: Searching.\nAction: web_search\n"
            'Action Input: {"query": "test"}',
            "Thought: Still searching.\nAction: web_search\n"
            'Action Input: {"query": "test2"}',
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=2)

        with pytest.raises(RuntimeError):
            agent.run("Loop query")

        assert len(agent.steps) == 2


class TestReActAgentMalformedOutput:
    """Test handling of unexpected LLM output formats."""

    def test_missing_action_produces_error_observation(self, mock_llm, mock_tools):
        """When LLM gives a thought but no action, the agent sends an error back."""
        mock_llm.add_sequential_responses([
            "Thought: I'm confused and don't know what to do.",
            "Thought: I now have enough information.\nFinal Answer: Sorry, I could not help.",
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("Confusing question")

        assert "could not help" in result
        assert agent.steps[0].action is None

    def test_invalid_json_action_input(self, mock_llm, mock_tools):
        """When Action Input is not valid JSON, the agent wraps it as a string."""
        mock_llm.add_sequential_responses([
            (
                "Thought: Let me search.\n"
                "Action: web_search\n"
                "Action Input: just a plain string, not json"
            ),
            "Thought: Got it.\nFinal Answer: Found the answer.",
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("Search for something")

        assert result == "Found the answer."
        # The parser should have wrapped the plain string into a dict
        assert agent.steps[0].action_input is not None

    def test_unknown_tool_returns_error(self, mock_llm, mock_tools):
        """Using a tool that doesn't exist returns an error observation."""
        mock_llm.add_sequential_responses([
            (
                "Thought: I'll use a nonexistent tool.\n"
                "Action: fake_tool\n"
                'Action Input: {"param": "value"}'
            ),
            "Thought: That failed.\nFinal Answer: Tool was not available.",
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("Use a fake tool")

        assert "not available" in result.lower() or "Tool was not available" in result

    def test_direct_final_answer(self, mock_llm, mock_tools):
        """Agent can give a final answer on the first response without any tool call."""
        mock_llm.add_sequential_responses([
            "Thought: I already know this.\nFinal Answer: The sky is blue.",
        ])

        agent = ReActAgent(llm=mock_llm, tools=mock_tools, max_iterations=5)
        result = agent.run("What color is the sky?")

        assert result == "The sky is blue."
        assert len(agent.steps) == 1
        assert agent.steps[0].is_final is True
# updated: 2025-04-19
