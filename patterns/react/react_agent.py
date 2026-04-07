"""
ReAct (Reasoning + Acting) agent implementation.

The agent follows a loop:
  1. Prompt the LLM with the question and available tools
  2. Parse the response for Thought / Action / Action Input
  3. Execute the requested tool and capture the Observation
  4. Feed the observation back into the prompt and repeat
  5. Stop when the LLM outputs a Final Answer (or max iterations hit)

This is the most "classic" agent pattern. It's transparent (you can see
the reasoning) but can be token-heavy and fragile if the model drifts
out of the expected format.
"""

import re
import logging
from typing import Optional
from dataclasses import dataclass, field

from utils.llm import LLMClient
from utils.tools import ToolRegistry, create_default_registry

logger = logging.getLogger(__name__)


REACT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using the provided tools.

You MUST follow this exact format for every response:

Thought: <your reasoning about what to do next>
Action: <tool name>
Action Input: <arguments as JSON>

After receiving an Observation, continue with another Thought/Action cycle.

When you have the final answer, respond with:
Thought: I now have enough information to answer.
Final Answer: <your answer>

{tools}

Important:
- Always start with a Thought.
- Only use the tools listed above.
- Do not make up tool names.
- Action Input must be valid JSON.
"""


@dataclass
class AgentStep:
    """A single step in the ReAct loop."""
    thought: str
    action: Optional[str] = None
    action_input: Optional[dict] = None
    observation: Optional[str] = None
    is_final: bool = False
    final_answer: Optional[str] = None


class ReActAgent:
    """
    ReAct agent that interleaves reasoning with tool execution.

    Args:
        llm: An LLMClient instance for making API calls.
        tools: A ToolRegistry with available tools. Uses defaults if None.
        max_iterations: Safety cap on the number of reasoning loops.
        verbose: Whether to print each step to stdout.
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        tools: Optional[ToolRegistry] = None,
        max_iterations: int = 10,
        verbose: bool = False,
    ):
        self.llm = llm or LLMClient(provider="openai")
        self.tools = tools or create_default_registry()
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.steps: list[AgentStep] = []

    def run(self, question: str) -> str:
        """
        Run the ReAct loop on a question and return the final answer.

        Raises RuntimeError if max_iterations is exceeded without a final answer.
        """
        self.steps = []
        system_prompt = REACT_SYSTEM_PROMPT.format(tools=self.tools.to_prompt_string())
        messages: list[dict] = [{"role": "user", "content": question}]

        for iteration in range(self.max_iterations):
            logger.info(f"ReAct iteration {iteration + 1}/{self.max_iterations}")

            response = self.llm.chat_messages(messages, system=system_prompt)
            # If the LLM returns a tool_call dict (shouldn't with ReAct, but handle it)
            if isinstance(response, dict):
                response = f"Action: {response['tool_name']}\nAction Input: {response['tool_args']}"

            step = self._parse_response(response)
            self.steps.append(step)

            if self.verbose:
                self._print_step(step, iteration + 1)

            if step.is_final:
                return step.final_answer or "No answer produced."

            # Execute the action and get an observation
            if step.action and step.action_input is not None:
                observation = self.tools.execute(step.action, **step.action_input)
            elif step.action:
                observation = self.tools.execute(step.action)
            else:
                observation = "Error: No action was specified. Please provide an Action and Action Input."

            step.observation = observation

            # Build the assistant message and the observation for next turn
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        raise RuntimeError(
            f"ReAct agent exceeded {self.max_iterations} iterations without a final answer. "
            f"Last thought: {self.steps[-1].thought if self.steps else 'none'}"
        )

    def _parse_response(self, text: str) -> AgentStep:
        """
        Parse the LLM response into an AgentStep.

        Handles both intermediate steps (Thought/Action/Action Input) and
        final answers (Thought/Final Answer).
        """
        import json

        # Extract thought — everything between "Thought:" and the next label
        thought_match = re.search(
            r"Thought:\s*(.+?)(?=\n(?:Action:|Final Answer:)|$)",
            text,
            re.DOTALL,
        )
        thought = thought_match.group(1).strip() if thought_match else text.strip()

        # Check for final answer
        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            return AgentStep(
                thought=thought,
                is_final=True,
                final_answer=final_match.group(1).strip(),
            )

        # Extract action name — take the last occurrence to avoid matching
        # "Action:" that appears inside a Thought block
        action_matches = list(re.finditer(r"Action:\s*(\S+)", text))
        action = action_matches[-1].group(1).strip() if action_matches else None

        # Extract action input
        action_input = None
        input_match = re.search(r"Action Input:\s*(.+?)(?=\n(?:Thought:|$)|\Z)", text, re.DOTALL)
        if input_match:
            raw_input = input_match.group(1).strip()
            try:
                action_input = json.loads(raw_input)
            except json.JSONDecodeError:
                # Sometimes the model gives a plain string instead of JSON
                # Try to wrap it as the first parameter
                if action and self.tools.get(action):
                    tool = self.tools.get(action)
                    required = tool.parameters.get("required", [])
                    if required:
                        action_input = {required[0]: raw_input}
                    else:
                        action_input = {"input": raw_input}
                else:
                    action_input = {"input": raw_input}

        return AgentStep(thought=thought, action=action, action_input=action_input)

    def _print_step(self, step: AgentStep, iteration: int):
        """Pretty-print a step for debugging."""
        print(f"\n--- Step {iteration} ---")
        print(f"Thought: {step.thought}")
        if step.is_final:
            print(f"Final Answer: {step.final_answer}")
        else:
            print(f"Action: {step.action}")
            print(f"Action Input: {step.action_input}")
            if step.observation:
                print(f"Observation: {step.observation[:200]}...")

    def get_trajectory(self) -> list[dict]:
        """Return the full reasoning trajectory as a list of dicts."""
        trajectory = []
        for i, step in enumerate(self.steps):
            entry = {
                "step": i + 1,
                "thought": step.thought,
            }
            if step.is_final:
                entry["final_answer"] = step.final_answer
            else:
                entry["action"] = step.action
                entry["action_input"] = step.action_input
                entry["observation"] = step.observation
            trajectory.append(entry)
        return trajectory
# updated: 2025-03-21
# updated: 2025-03-28
# updated: 2025-04-01
# updated: 2025-04-03
# updated: 2025-04-07
# updated: 2025-04-17
# updated: 2025-04-22
# updated: 2025-04-25
# updated: 2025-04-30
# updated: 2025-05-12
# updated: 2025-08-18a
# updated: 2025-12-02
# updated: 2026-01-13a
# updated: 2026-04-07c
