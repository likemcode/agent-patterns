"""
Benchmark runner for comparing agent patterns.

Runs each pattern against a set of test questions organized by category
(math, research, coding, multi-step) and measures accuracy, token usage,
and cost. Results can be saved for comparison.

Usage:
    python benchmarks/benchmark_runner.py --patterns all --tasks math,research
    python benchmarks/benchmark_runner.py --patterns react,tool_use --tasks math
"""

import argparse
import json
import time
import logging
from typing import Optional
from dataclasses import dataclass, field

from utils.llm import LLMClient
from utils.tools import create_default_registry

logger = logging.getLogger(__name__)


# ── Test Questions ─────────────────────────────────────────────────────────────

BENCHMARK_TASKS = {
    "math": [
        {
            "question": "What is 15% of 240?",
            "expected": "36",
            "difficulty": "easy",
        },
        {
            "question": "A train leaves at 9am traveling at 60mph. Another leaves at 10am at 80mph. When does the second train catch up?",
            "expected": "1pm",
            "difficulty": "medium",
        },
        {
            "question": "What is the derivative of x^3 + 2x^2 - 5x + 3?",
            "expected": "3x^2 + 4x - 5",
            "difficulty": "medium",
        },
    ],
    "research": [
        {
            "question": "What is the capital of Australia?",
            "expected": "Canberra",
            "difficulty": "easy",
        },
        {
            "question": "Who developed the theory of general relativity?",
            "expected": "Einstein",
            "difficulty": "easy",
        },
    ],
    "coding": [
        {
            "question": "Write a Python function to check if a string is a palindrome.",
            "expected_contains": ["def ", "palindrome"],
            "difficulty": "easy",
        },
        {
            "question": "Write a function to find the nth Fibonacci number using dynamic programming.",
            "expected_contains": ["def ", "fib"],
            "difficulty": "medium",
        },
    ],
    "multi_step": [
        {
            "question": "Find the population of Tokyo, convert it to binary, and count the number of 1s in the result.",
            "expected_contains": ["binary", "1"],
            "difficulty": "hard",
        },
    ],
}


@dataclass
class BenchmarkResult:
    """Result of running one pattern on one task."""
    pattern: str
    task_category: str
    question: str
    answer: str
    expected: str
    is_correct: bool
    elapsed_seconds: float
    token_usage: Optional[str] = None
    error: Optional[str] = None


@dataclass
class BenchmarkSummary:
    """Aggregated results for one pattern across all tasks."""
    pattern: str
    total_tasks: int = 0
    correct: int = 0
    accuracy: float = 0.0
    avg_time: float = 0.0
    results_by_category: dict = field(default_factory=dict)


def check_answer(answer: str, task: dict) -> bool:
    """Check if an answer is correct based on expected value or keywords."""
    answer_lower = answer.lower().strip()
    if "expected" in task:
        return task["expected"].lower() in answer_lower
    if "expected_contains" in task:
        return all(kw.lower() in answer_lower for kw in task["expected_contains"])
    return False


def run_pattern(pattern_name: str, question: str, llm: LLMClient) -> tuple[str, float]:
    """
    Run a specific pattern on a question.

    Returns (answer, elapsed_seconds).
    """
    tools = create_default_registry()
    start = time.time()

    try:
        if pattern_name == "react":
            from patterns.react.react_agent import ReActAgent
            agent = ReActAgent(llm=llm, tools=tools, max_iterations=8)
            answer = agent.run(question)

        elif pattern_name == "tool_use":
            from patterns.tool_use.tool_agent import ToolAgent
            agent = ToolAgent(llm=llm, tools=tools, max_tool_calls=8)
            answer = agent.run(question)

        elif pattern_name == "chain_of_thought":
            from patterns.chain_of_thought.cot_agent import ChainOfThoughtAgent
            agent = ChainOfThoughtAgent(llm=llm)
            result = agent.run(question)
            answer = result.conclusion

        elif pattern_name == "reflection":
            from patterns.reflection.reflection_agent import ReflectionAgent
            agent = ReflectionAgent(llm=llm, max_rounds=2)
            result = agent.run(question)
            answer = result.final_response

        elif pattern_name == "plan_and_execute":
            from patterns.plan_and_execute.plan_execute_agent import PlanAndExecuteAgent
            agent = PlanAndExecuteAgent(llm=llm, tools=tools)
            result = agent.run(question)
            answer = result.final_answer

        else:
            answer = f"Unknown pattern: {pattern_name}"

    except Exception as e:
        logger.error(f"Pattern {pattern_name} failed: {e}")
        answer = f"ERROR: {e}"

    elapsed = time.time() - start
    return answer, elapsed


def run_benchmarks(
    patterns: list[str],
    task_categories: list[str],
    llm: LLMClient,
) -> list[BenchmarkResult]:
    """Run all specified patterns against all specified task categories."""
    results: list[BenchmarkResult] = []

    for pattern in patterns:
        for category in task_categories:
            if category not in BENCHMARK_TASKS:
                logger.warning(f"Unknown task category: {category}")
                continue

            tasks = BENCHMARK_TASKS[category]
            for task in tasks:
                question = task["question"]
                logger.info(f"Running {pattern} on [{category}]: {question[:60]}...")

                answer, elapsed = run_pattern(pattern, question, llm)
                is_correct = check_answer(answer, task)

                results.append(BenchmarkResult(
                    pattern=pattern,
                    task_category=category,
                    question=question,
                    answer=answer,
                    expected=task.get("expected", str(task.get("expected_contains", ""))),
                    is_correct=is_correct,
                    elapsed_seconds=elapsed,
                    token_usage=llm.get_usage_summary(),
                ))

    return results


def summarize_results(results: list[BenchmarkResult]) -> dict[str, BenchmarkSummary]:
    """Aggregate results by pattern."""
    summaries: dict[str, BenchmarkSummary] = {}

    for r in results:
        if r.pattern not in summaries:
            summaries[r.pattern] = BenchmarkSummary(pattern=r.pattern)

        s = summaries[r.pattern]
        s.total_tasks += 1
        if r.is_correct:
            s.correct += 1

        if r.task_category not in s.results_by_category:
            s.results_by_category[r.task_category] = {"total": 0, "correct": 0}
        s.results_by_category[r.task_category]["total"] += 1
        if r.is_correct:
            s.results_by_category[r.task_category]["correct"] += 1

    for s in summaries.values():
        s.accuracy = s.correct / s.total_tasks if s.total_tasks > 0 else 0.0
        times = [r.elapsed_seconds for r in results if r.pattern == s.pattern]
        s.avg_time = sum(times) / len(times) if times else 0.0

    return summaries


def print_summary(summaries: dict[str, BenchmarkSummary]):
    """Print a formatted summary table."""
    print("\n" + "=" * 70)
    print(f"{'Pattern':<20} {'Accuracy':>10} {'Avg Time':>10} {'Tasks':>8}")
    print("-" * 70)
    for name, s in sorted(summaries.items()):
        print(f"{name:<20} {s.accuracy:>9.0%} {s.avg_time:>9.1f}s {s.total_tasks:>8}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Run agent pattern benchmarks")
    parser.add_argument(
        "--patterns",
        default="all",
        help="Comma-separated pattern names or 'all'",
    )
    parser.add_argument(
        "--tasks",
        default="math,research,coding,multi_step",
        help="Comma-separated task categories",
    )
    parser.add_argument("--provider", default="openai", help="LLM provider")
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    all_patterns = ["react", "tool_use", "chain_of_thought", "reflection", "plan_and_execute"]
    patterns = all_patterns if args.patterns == "all" else args.patterns.split(",")
    categories = args.tasks.split(",")

    llm = LLMClient(provider=args.provider, model=args.model)
    results = run_benchmarks(patterns, categories, llm)
    summaries = summarize_results(results)
    print_summary(summaries)


if __name__ == "__main__":
    main()
# updated: 2025-06-25
# updated: 2025-09-18a
# updated: 2026-02-12
