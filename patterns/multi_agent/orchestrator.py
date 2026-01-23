"""
Multi-agent orchestrator — a supervisor agent that coordinates specialized workers.

This is the most complex pattern. A supervisor agent breaks tasks into
subtasks, delegates to specialized worker agents, collects results, and
synthesizes a final answer.

The hard part is message passing: how much context does each worker need?
Too much and tokens explode. Too little and workers lack context. I settled
on a "briefing" approach where the supervisor writes a focused brief for
each worker based on the current state.

Impressive in demos, painful in production. The coordination overhead is
real and debugging multi-agent interactions is much harder than debugging
a single agent loop.
"""

import json
import logging
from typing import Optional, Callable
from dataclasses import dataclass, field

from utils.llm import LLMClient

logger = logging.getLogger(__name__)


SUPERVISOR_PROMPT = """You are a supervisor coordinating a team of specialized agents to accomplish a task.

Available agents:
{agent_descriptions}

Your job:
1. Break the task into subtasks.
2. Assign each subtask to the best agent.
3. After receiving results, decide if more work is needed or if you can synthesize a final answer.

Respond in JSON:
{{
    "status": "delegate" or "synthesize",
    "assignments": [
        {{"agent": "<agent name>", "task": "<specific subtask>", "context": "<relevant context>"}}
    ],
    "synthesis": "<final answer, only if status is synthesize>",
    "reasoning": "<your reasoning>"
}}

Respond with ONLY the JSON."""


WORKER_PROMPT = """You are the {agent_name} agent. {agent_description}

Your task: {task}

Context from the supervisor: {context}

Complete this task to the best of your ability. Be thorough but concise."""


@dataclass
class WorkerAgent:
    """Definition of a specialized worker agent."""
    name: str
    description: str
    system_prompt: str = ""
    handler: Optional[Callable[[str, str], str]] = None  # (task, context) -> result
    llm: Optional[LLMClient] = None


@dataclass
class Assignment:
    """A task assigned to a worker."""
    agent_name: str
    task: str
    context: str
    result: Optional[str] = None
    status: str = "pending"


@dataclass
class OrchestratorRound:
    """One round of supervisor delegation and worker execution."""
    round_num: int
    supervisor_reasoning: str
    assignments: list[Assignment]
    is_final: bool = False


@dataclass
class OrchestratorResult:
    """Full result from multi-agent orchestration."""
    task: str
    rounds: list[OrchestratorRound]
    final_answer: str
    total_assignments: int
    agents_used: list[str]


class MultiAgentOrchestrator:
    """
    Supervisor agent that coordinates multiple specialized worker agents.

    The orchestration loop:
    1. Supervisor analyzes the task and creates assignments
    2. Workers execute their assigned subtasks
    3. Supervisor reviews results and either delegates more work or synthesizes

    Args:
        supervisor_llm: LLM for the supervisor agent.
        default_worker_llm: Default LLM for workers without their own.
        max_rounds: Maximum orchestration rounds.
        verbose: Whether to print orchestration details.
    """

    def __init__(
        self,
        supervisor_llm: Optional[LLMClient] = None,
        default_worker_llm: Optional[LLMClient] = None,
        max_rounds: int = 5,
        verbose: bool = False,
    ):
        self.supervisor_llm = supervisor_llm or LLMClient(provider="openai")
        self.default_worker_llm = default_worker_llm or self.supervisor_llm
        self.max_rounds = max_rounds
        self.verbose = verbose
        self.workers: dict[str, WorkerAgent] = {}

    def add_worker(self, worker: WorkerAgent):
        """Register a worker agent."""
        if worker.llm is None:
            worker.llm = self.default_worker_llm
        self.workers[worker.name] = worker
        logger.debug(f"Registered worker: {worker.name}")

    def run(self, task: str) -> OrchestratorResult:
        """
        Run the multi-agent orchestration loop.

        The supervisor will delegate work to workers across multiple rounds
        until it decides it has enough information to synthesize a final answer.
        """
        if not self.workers:
            raise ValueError("No workers registered. Add workers with add_worker().")

        rounds: list[OrchestratorRound] = []
        all_results: list[dict] = []  # Accumulated results across rounds
        total_assignments = 0
        agents_used: set[str] = set()

        for round_num in range(1, self.max_rounds + 1):
            logger.info(f"Orchestration round {round_num}/{self.max_rounds}")

            # Ask supervisor what to do
            supervisor_response = self._get_supervisor_decision(task, all_results)

            if self.verbose:
                print(f"\n=== Round {round_num} ===")
                print(f"Supervisor reasoning: {supervisor_response.get('reasoning', '')}")

            # Check if supervisor wants to synthesize
            if supervisor_response.get("status") == "synthesize":
                final_answer = supervisor_response.get("synthesis", "")
                rounds.append(OrchestratorRound(
                    round_num=round_num,
                    supervisor_reasoning=supervisor_response.get("reasoning", ""),
                    assignments=[],
                    is_final=True,
                ))
                return OrchestratorResult(
                    task=task,
                    rounds=rounds,
                    final_answer=final_answer,
                    total_assignments=total_assignments,
                    agents_used=sorted(agents_used),
                )

            # Execute assignments
            assignments_data = supervisor_response.get("assignments", [])
            round_assignments: list[Assignment] = []

            for a in assignments_data:
                agent_name = a.get("agent", "")
                subtask = a.get("task", "")
                context = a.get("context", "")

                assignment = Assignment(
                    agent_name=agent_name,
                    task=subtask,
                    context=context,
                )

                if agent_name not in self.workers:
                    logger.warning(f"Unknown worker '{agent_name}', skipping.")
                    assignment.status = "failed"
                    assignment.result = f"Error: No agent named '{agent_name}' is available."
                else:
                    if self.verbose:
                        print(f"\n  Delegating to {agent_name}: {subtask[:100]}")

                    result = self._execute_worker(agent_name, subtask, context)
                    assignment.result = result
                    assignment.status = "completed"
                    agents_used.add(agent_name)

                    if self.verbose:
                        print(f"  {agent_name} result: {result[:200]}...")

                round_assignments.append(assignment)
                total_assignments += 1

                # Accumulate results
                all_results.append({
                    "agent": agent_name,
                    "task": subtask,
                    "result": assignment.result,
                    "round": round_num,
                })

            rounds.append(OrchestratorRound(
                round_num=round_num,
                supervisor_reasoning=supervisor_response.get("reasoning", ""),
                assignments=round_assignments,
            ))

        # Max rounds exceeded — force synthesis
        logger.warning("Max rounds exceeded, forcing synthesis.")
        final_answer = self._force_synthesize(task, all_results)

        return OrchestratorResult(
            task=task,
            rounds=rounds,
            final_answer=final_answer,
            total_assignments=total_assignments,
            agents_used=sorted(agents_used),
        )

    def _get_supervisor_decision(self, task: str, previous_results: list[dict]) -> dict:
        """Ask the supervisor what to do next."""
        agent_descs = "\n".join(
            f"- {w.name}: {w.description}" for w in self.workers.values()
        )
        system = SUPERVISOR_PROMPT.format(agent_descriptions=agent_descs)

        results_str = ""
        if previous_results:
            results_str = "\n\nPrevious results:\n"
            for r in previous_results:
                results_str += f"  [{r['agent']}] Task: {r['task']}\n"
                results_str += f"    Result: {r['result'][:300]}\n"

        prompt = f"Task: {task}{results_str}"
        raw = self.supervisor_llm.chat(prompt, system=system)
        if isinstance(raw, dict):
            raw = json.dumps(raw)

        return self._parse_json(raw)

    def _execute_worker(self, agent_name: str, task: str, context: str) -> str:
        """Execute a subtask using a worker agent."""
        worker = self.workers[agent_name]

        # If the worker has a custom handler, use it
        if worker.handler:
            try:
                return worker.handler(task, context)
            except Exception as e:
                return f"Worker error: {type(e).__name__}: {e}"

        # Otherwise, use the LLM with the worker's system prompt
        prompt = WORKER_PROMPT.format(
            agent_name=worker.name,
            agent_description=worker.description,
            task=task,
            context=context,
        )
        system = worker.system_prompt or f"You are the {worker.name} agent. {worker.description}"
        result = worker.llm.chat(prompt, system=system)
        if isinstance(result, dict):
            result = str(result)
        return result

    def _force_synthesize(self, task: str, all_results: list[dict]) -> str:
        """Force the supervisor to produce a final answer."""
        results_str = "\n".join(
            f"  [{r['agent']}] {r['task']}: {r['result'][:200]}" for r in all_results
        )
        prompt = (
            f"Task: {task}\n\n"
            f"All results collected:\n{results_str}\n\n"
            f"Please synthesize a final answer from all the above results."
        )
        response = self.supervisor_llm.chat(prompt)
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
            return {"status": "synthesize", "synthesis": raw, "reasoning": "Parse error, returning raw."}
# updated: 2025-10-08
# updated: 2025-10-10
# updated: 2025-10-27
# updated: 2025-12-22
# updated: 2026-01-20
# updated: 2026-01-23b
