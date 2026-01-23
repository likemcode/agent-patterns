"""
Plan and Execute agent pattern.

The idea: separate planning from execution. First, have the LLM create
a complete plan for the task. Then execute each step one at a time. After
each step, check if the plan still makes sense and replan if needed.

This is my favorite pattern conceptually but the hardest to get right.
The main problem: plans go stale. If step 3 reveals that step 4 is
impossible, you need to replan. The replanning check adds cost but
is essential for non-trivial tasks.

Best for well-defined multi-step workflows like "research X, summarize
findings, draft email." For more exploratory tasks, ReAct is usually
a better fit.
"""

import json
import logging
from typing import Optional
from dataclasses import dataclass, field

from utils.llm import LLMClient
from utils.tools import ToolRegistry, create_default_registry

logger = logging.getLogger(__name__)


PLANNER_PROMPT = """You are a planning assistant. Given a task, create a step-by-step plan to accomplish it.

Available tools: {tool_names}

Respond in this JSON format:
{{
    "goal": "<restate the goal clearly>",
    "steps": [
        {{"step": 1, "description": "<what to do>", "tool": "<tool name or 'none'>", "depends_on": []}},
        {{"step": 2, "description": "<what to do>", "tool": "<tool name or 'none'>", "depends_on": [1]}}
    ]
}}

Rules:
- Keep the plan concise (3-7 steps for most tasks).
- Each step should be a single, actionable item.
- Specify which tool to use if applicable, or "none" for reasoning steps.
- List dependencies (which previous steps must complete first).
- Respond with ONLY the JSON."""


EXECUTOR_PROMPT = """You are executing step {step_num} of a plan.

Overall goal: {goal}
Current step: {step_description}

Previous results:
{previous_results}

{tool_instruction}

Execute this step and provide the result."""


REPLAN_PROMPT = """You are evaluating whether a plan needs adjustment.

Original goal: {goal}
Original plan: {plan_summary}

Steps completed so far:
{completed_steps}

Latest result: {latest_result}

Does the remaining plan still make sense? Respond in JSON:
{{
    "plan_still_valid": true/false,
    "reason": "<explanation>",
    "revised_steps": []  // only if plan_still_valid is false
}}

Respond with ONLY the JSON."""


@dataclass
class PlanStep:
    """A single step in the plan."""
    step_num: int
    description: str
    tool: str
    depends_on: list[int]
    status: str = "pending"  # pending, running, completed, failed
    result: Optional[str] = None


@dataclass
class Plan:
    """A complete execution plan."""
    goal: str
    steps: list[PlanStep]
    was_replanned: bool = False


@dataclass
class PlanExecuteResult:
    """Full result from plan and execute."""
    task: str
    plan: Plan
    step_results: list[dict]
    final_answer: str
    replan_count: int


class PlanAndExecuteAgent:
    """
    Agent that plans first, then executes step by step.

    Args:
        llm: An LLMClient instance.
        tools: A ToolRegistry with available tools.
        enable_replanning: Check after each step if plan needs adjustment.
        max_replans: Maximum number of times to replan.
        verbose: Whether to print plan and step results.
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        tools: Optional[ToolRegistry] = None,
        enable_replanning: bool = True,
        max_replans: int = 3,
        verbose: bool = False,
    ):
        self.llm = llm or LLMClient(provider="openai")
        self.tools = tools or create_default_registry()
        self.enable_replanning = enable_replanning
        self.max_replans = max_replans
        self.verbose = verbose

    def run(self, task: str) -> PlanExecuteResult:
        """
        Plan and execute a task.

        Returns a PlanExecuteResult with the plan, step results, and final answer.
        """
        # Step 1: Create the plan
        plan = self._create_plan(task)
        if self.verbose:
            print(f"\n=== Plan for: {plan.goal} ===")
            for s in plan.steps:
                print(f"  {s.step_num}. {s.description} [tool: {s.tool}]")

        step_results: list[dict] = []
        replan_count = 0

        # Step 2: Execute each step
        for i, step in enumerate(plan.steps):
            step.status = "running"
            logger.info(f"Executing step {step.step_num}: {step.description}")

            if self.verbose:
                print(f"\n--- Executing Step {step.step_num} ---")
                print(f"  {step.description}")

            result = self._execute_step(step, plan.goal, step_results)
            step.status = "completed"
            step.result = result

            step_results.append({
                "step": step.step_num,
                "description": step.description,
                "result": result,
            })

            if self.verbose:
                print(f"  Result: {result[:200]}{'...' if len(result) > 200 else ''}")

            # Step 3: Check if we need to replan
            if self.enable_replanning and i < len(plan.steps) - 1 and replan_count < self.max_replans:
                needs_replan, new_steps = self._check_replan(plan, step_results, result)
                if needs_replan and new_steps:
                    logger.info("Replanning based on new information.")
                    replan_count += 1
                    # Replace remaining steps
                    completed = plan.steps[:i + 1]
                    plan.steps = completed + new_steps
                    plan.was_replanned = True
                    if self.verbose:
                        print("\n  [Replanned! New remaining steps:]")
                        for s in new_steps:
                            print(f"    {s.step_num}. {s.description}")

        # Step 4: Synthesize final answer
        final_answer = self._synthesize(plan.goal, step_results)

        return PlanExecuteResult(
            task=task,
            plan=plan,
            step_results=step_results,
            final_answer=final_answer,
            replan_count=replan_count,
        )

    def _create_plan(self, task: str) -> Plan:
        """Use the LLM to create an execution plan."""
        tool_names = ", ".join(self.tools.tool_names) if self.tools.tool_names else "none"
        system = PLANNER_PROMPT.format(tool_names=tool_names)
        raw = self.llm.chat(task, system=system)
        if isinstance(raw, dict):
            raw = json.dumps(raw)

        data = self._parse_json(raw)
        steps = []
        for s in data.get("steps", []):
            steps.append(PlanStep(
                step_num=s.get("step", len(steps) + 1),
                description=s.get("description", ""),
                tool=s.get("tool", "none"),
                depends_on=s.get("depends_on", []),
            ))

        return Plan(goal=data.get("goal", task), steps=steps)

    def _execute_step(self, step: PlanStep, goal: str, previous: list[dict]) -> str:
        """Execute a single plan step."""
        prev_str = "\n".join(
            f"  Step {r['step']}: {r['result']}" for r in previous
        ) if previous else "  (none yet)"

        if step.tool and step.tool != "none":
            tool_instruction = f"Use the '{step.tool}' tool to accomplish this step."
        else:
            tool_instruction = "This is a reasoning step — no tool needed."

        prompt = EXECUTOR_PROMPT.format(
            step_num=step.step_num,
            goal=goal,
            step_description=step.description,
            previous_results=prev_str,
            tool_instruction=tool_instruction,
        )

        # If a tool is specified, try to use it
        if step.tool and step.tool != "none" and self.tools.get(step.tool):
            # Ask the LLM what arguments to pass
            response = self.llm.chat(prompt)
            if isinstance(response, dict):
                response = str(response)
            return response
        else:
            response = self.llm.chat(prompt)
            if isinstance(response, dict):
                response = str(response)
            return response

    def _check_replan(self, plan: Plan, completed: list[dict], latest_result: str) -> tuple[bool, list[PlanStep]]:
        """Check if the plan needs adjustment after the latest step."""
        plan_summary = "\n".join(f"  {s.step_num}. {s.description}" for s in plan.steps)
        completed_str = "\n".join(f"  Step {r['step']}: {r['result'][:100]}" for r in completed)

        prompt = REPLAN_PROMPT.format(
            goal=plan.goal,
            plan_summary=plan_summary,
            completed_steps=completed_str,
            latest_result=latest_result[:500],
        )

        raw = self.llm.chat(prompt)
        if isinstance(raw, dict):
            raw = json.dumps(raw)

        data = self._parse_json(raw)
        if data.get("plan_still_valid", True):
            return False, []

        new_steps = []
        for s in data.get("revised_steps", []):
            new_steps.append(PlanStep(
                step_num=s.get("step", len(completed) + len(new_steps) + 1),
                description=s.get("description", ""),
                tool=s.get("tool", "none"),
                depends_on=s.get("depends_on", []),
            ))
        return True, new_steps

    def _synthesize(self, goal: str, results: list[dict]) -> str:
        """Synthesize a final answer from all step results."""
        results_str = "\n".join(
            f"Step {r['step']}: {r['description']}\n  Result: {r['result']}" for r in results
        )
        prompt = (
            f"Goal: {goal}\n\n"
            f"Completed steps and results:\n{results_str}\n\n"
            f"Based on all the above, provide a clear final answer to the original goal."
        )
        response = self.llm.chat(prompt)
        if isinstance(response, dict):
            response = str(response)
        return response

    def _parse_json(self, raw: str) -> dict:
        """Parse JSON from LLM response, handling markdown fences."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error: {e}")
            return {}
# updated: 2025-09-08
# updated: 2025-09-11
# updated: 2025-09-15
# updated: 2025-09-22
# updated: 2025-09-26
# updated: 2025-09-29
# updated: 2026-01-23a
