"""
Reflection (self-critique) agent pattern.

The loop is: generate -> critique -> revise.

The agent produces an initial output, then a "critic" reviews it for
errors, missing pieces, or improvements. If the critic finds issues,
the agent revises. Two passes seems to be the sweet spot — after that
you get diminishing returns and sometimes the critic starts introducing
new problems.

Tested on code generation: the reflection step caught real bugs about
40% of the time. Most common catches: off-by-one errors, missing edge
cases, incorrect return types.
"""

import json
import logging
from typing import Optional
from dataclasses import dataclass, field

from utils.llm import LLMClient

logger = logging.getLogger(__name__)


GENERATOR_PROMPT = """You are an expert assistant. Produce a high-quality response to the user's request.

Be thorough, accurate, and well-structured. This is your first draft — focus on getting the content right."""

CRITIC_PROMPT = """You are a meticulous reviewer. Your job is to critique the following response and identify any issues.

Original request: {request}

Response to review:
{response}

Analyze the response for:
1. Factual errors or incorrect logic
2. Missing edge cases or incomplete handling
3. Unclear or ambiguous explanations
4. Code bugs (if applicable): off-by-one errors, wrong types, unhandled exceptions
5. Potential improvements

Respond in this JSON format:
{{
    "has_issues": true/false,
    "issues": [
        {{"severity": "high/medium/low", "description": "...", "suggestion": "..."}}
    ],
    "overall_assessment": "brief summary"
}}

Be honest but fair. Only flag real issues, not stylistic preferences.
Respond with ONLY the JSON."""

REVISION_PROMPT = """You are an expert assistant revising your previous response based on feedback.

Original request: {request}

Your previous response:
{previous_response}

Reviewer feedback:
{feedback}

Please produce an improved response that addresses all the issues raised.
Keep what was good about the original and fix what was wrong."""


@dataclass
class CritiqueResult:
    """Structured result from the critic."""
    has_issues: bool
    issues: list[dict]
    overall_assessment: str
    raw_response: str


@dataclass
class ReflectionResult:
    """Full result from the reflection loop."""
    request: str
    initial_response: str
    critiques: list[CritiqueResult]
    revisions: list[str]
    final_response: str
    num_rounds: int


class ReflectionAgent:
    """
    Agent that generates a response, critiques it, and revises.

    Args:
        llm: An LLMClient instance.
        max_rounds: Maximum number of critique-revise cycles.
        stop_on_no_issues: Stop early if the critic finds no issues.
        verbose: Whether to print each round to stdout.
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        max_rounds: int = 2,
        stop_on_no_issues: bool = True,
        verbose: bool = False,
    ):
        self.llm = llm or LLMClient(provider="openai")
        self.max_rounds = max_rounds
        self.stop_on_no_issues = stop_on_no_issues
        self.verbose = verbose

    def run(self, request: str) -> ReflectionResult:
        """
        Run the reflection loop: generate -> critique -> revise.

        Returns a ReflectionResult with the full history of revisions.
        """
        # Step 1: Initial generation
        logger.info("Generating initial response...")
        current_response = self.llm.chat(request, system=GENERATOR_PROMPT)
        if isinstance(current_response, dict):
            current_response = str(current_response)

        if self.verbose:
            print(f"\n=== Initial Response ===\n{current_response[:500]}...")

        critiques: list[CritiqueResult] = []
        revisions: list[str] = []
        initial_response = current_response

        # Step 2-3: Critique and revise loop
        for round_num in range(self.max_rounds):
            logger.info(f"Reflection round {round_num + 1}/{self.max_rounds}")

            # Critique
            critique = self._critique(request, current_response)
            critiques.append(critique)

            if self.verbose:
                print(f"\n=== Critique (Round {round_num + 1}) ===")
                print(f"Has issues: {critique.has_issues}")
                for issue in critique.issues:
                    print(f"  [{issue.get('severity', '?')}] {issue.get('description', '')}")

            # Stop early if no issues found
            if self.stop_on_no_issues and not critique.has_issues:
                logger.info(f"No issues found in round {round_num + 1}, stopping early.")
                break

            # Revise
            feedback = self._format_feedback(critique)
            revised = self._revise(request, current_response, feedback)
            revisions.append(revised)
            current_response = revised

            if self.verbose:
                print(f"\n=== Revised Response (Round {round_num + 1}) ===")
                print(f"{current_response[:500]}...")

        return ReflectionResult(
            request=request,
            initial_response=initial_response,
            critiques=critiques,
            revisions=revisions,
            final_response=current_response,
            num_rounds=len(critiques),
        )

    def _critique(self, request: str, response: str) -> CritiqueResult:
        """Run the critic on a response."""
        prompt = CRITIC_PROMPT.format(request=request, response=response)
        raw = self.llm.chat(prompt)
        if isinstance(raw, dict):
            raw = json.dumps(raw)

        # Parse the critique JSON
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)

        try:
            data = json.loads(cleaned)
            return CritiqueResult(
                has_issues=data.get("has_issues", False),
                issues=data.get("issues", []),
                overall_assessment=data.get("overall_assessment", ""),
                raw_response=raw,
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse critique JSON: {e}")
            return CritiqueResult(
                has_issues=True,
                issues=[{"severity": "medium", "description": "Could not parse critique", "suggestion": "Review manually"}],
                overall_assessment="Critique parsing failed",
                raw_response=raw,
            )

    def _revise(self, request: str, previous: str, feedback: str) -> str:
        """Generate a revised response based on feedback."""
        prompt = REVISION_PROMPT.format(
            request=request,
            previous_response=previous,
            feedback=feedback,
        )
        revised = self.llm.chat(prompt)
        if isinstance(revised, dict):
            revised = str(revised)
        return revised

    def _format_feedback(self, critique: CritiqueResult) -> str:
        """Format a CritiqueResult into a human-readable feedback string."""
        lines = [f"Overall: {critique.overall_assessment}", "", "Issues found:"]
        for i, issue in enumerate(critique.issues, 1):
            severity = issue.get("severity", "unknown")
            desc = issue.get("description", "No description")
            suggestion = issue.get("suggestion", "No suggestion")
            lines.append(f"  {i}. [{severity.upper()}] {desc}")
            lines.append(f"     Suggestion: {suggestion}")
        return "\n".join(lines)
# updated: 2025-07-10
# updated: 2025-07-14
# updated: 2025-07-17
# updated: 2025-07-24
# updated: 2025-08-18b
# updated: 2026-01-16a
