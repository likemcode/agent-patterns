"""
Research Assistant — combines Router + ReAct patterns.

Classifies incoming queries into types (factual, analytical, creative)
and routes each to an appropriate agent configuration. Factual questions
go to a ReAct agent with search tools. Analytical questions get chain-of-
thought reasoning. Creative questions use direct generation.

Usage:
    python examples/research_assistant.py "What caused the 2008 financial crisis?"
    python examples/research_assistant.py "Write a haiku about machine learning"
    python examples/research_assistant.py "Compare Python and Rust for web servers"

Requires OPENAI_API_KEY or ANTHROPIC_API_KEY set in environment.
"""

import sys
import logging

from utils.llm import LLMClient
from utils.tools import create_default_registry
from patterns.router.router_agent import RouterAgent, Route
from patterns.react.react_agent import ReActAgent
from patterns.chain_of_thought.cot_agent import ChainOfThoughtAgent

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_factual_handler(llm: LLMClient):
    """Return a handler that uses ReAct with search tools for factual questions."""
    tools = create_default_registry()

    def handle(query: str) -> str:
        agent = ReActAgent(llm=llm, tools=tools, max_iterations=6, verbose=True)
        return agent.run(query)

    return handle


def build_analytical_handler(llm: LLMClient):
    """Return a handler that uses Chain of Thought for analytical questions."""

    def handle(query: str) -> str:
        agent = ChainOfThoughtAgent(llm=llm, require_high_confidence=True)
        result = agent.run(query)
        steps = "\n".join(f"  {s}" for s in result.reasoning_steps)
        return (
            f"Reasoning:\n{steps}\n\n"
            f"Conclusion: {result.conclusion}\n"
            f"Confidence: {result.confidence:.0%}"
        )

    return handle


def build_creative_handler(llm: LLMClient):
    """Return a handler that generates creative content directly."""

    def handle(query: str) -> str:
        system = (
            "You are a creative writing assistant. Be imaginative, "
            "expressive, and original. Match the tone and format the "
            "user is asking for."
        )
        return llm.chat(query, system=system)

    return handle


def build_research_assistant(llm: LLMClient) -> RouterAgent:
    """
    Build the research assistant router with three specialized routes.

    Routes:
        factual   -- Questions with definitive answers (who, what, when, where)
        analytical -- Questions requiring reasoning or comparison
        creative   -- Requests for original content generation
    """
    router = RouterAgent(llm=llm, confidence_threshold=0.6, verbose=True)

    router.add_route(Route(
        name="factual",
        description="Factual questions with definitive answers. Who, what, when, where questions. Lookups and definitions.",
        handler=build_factual_handler(llm),
        keywords=["who", "what", "when", "where", "define", "population"],
    ))

    router.add_route(Route(
        name="analytical",
        description="Questions requiring analysis, comparison, reasoning, or explanation of why/how something works.",
        handler=build_analytical_handler(llm),
        keywords=["compare", "why", "how", "analyze", "explain", "difference"],
    ))

    router.add_route(Route(
        name="creative",
        description="Requests for creative content: stories, poems, brainstorming, rewriting, or imaginative tasks.",
        handler=build_creative_handler(llm),
        keywords=["write", "poem", "story", "haiku", "brainstorm", "creative"],
    ))

    # Fallback uses the analytical handler as a reasonable default
    router.set_fallback(build_analytical_handler(llm))

    return router


def main():
    if len(sys.argv) < 2:
        print("Usage: python examples/research_assistant.py <question>")
        print('Example: python examples/research_assistant.py "What is quantum computing?"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    print(f"\nQuery: {query}\n")

    llm = LLMClient(provider="openai")
    assistant = build_research_assistant(llm)
    result = assistant.run(query)

    print(f"\n{'=' * 60}")
    print(f"Route: {result.routing.category} ({result.routing.confidence:.0%})")
    print(f"Fallback used: {result.fallback_used}")
    print(f"{'=' * 60}")
    print(f"\n{result.response}")
    print(f"\nToken usage: {llm.get_usage_summary()}")


if __name__ == "__main__":
    main()
# updated: 2025-10-17
