"""
Router agent — classifies incoming queries and dispatches to specialized sub-agents.

The idea: different types of questions need different handling. A math
question shouldn't go through the same pipeline as a creative writing
request. The router classifies first, then delegates to the best handler.

The classification step adds ~200ms latency and ~500 tokens overhead.
Worth it when you have 3+ distinct task types. For narrow-domain
assistants, skip the router.
"""

import json
import logging
from typing import Optional, Callable
from dataclasses import dataclass, field

from utils.llm import LLMClient

logger = logging.getLogger(__name__)


CLASSIFIER_PROMPT = """You are a query classifier. Analyze the user's query and determine which category it belongs to.

Available categories:
{categories}

Respond in this exact JSON format:
{{
    "category": "<category name>",
    "confidence": <float 0-1>,
    "reasoning": "<brief explanation>"
}}

Respond with ONLY the JSON, no other text."""


@dataclass
class Route:
    """Defines a route: a category name, description, and handler."""
    name: str
    description: str
    handler: Callable[[str], str]
    keywords: list[str] = field(default_factory=list)


@dataclass
class RoutingDecision:
    """The result of classifying a query."""
    query: str
    category: str
    confidence: float
    reasoning: str
    raw_classification: str


@dataclass
class RouterResult:
    """Full result from the router agent."""
    query: str
    routing: RoutingDecision
    response: str
    fallback_used: bool = False


class RouterAgent:
    """
    Routes queries to specialized handlers based on classification.

    The router uses an LLM to classify the query into one of the registered
    categories, then delegates to the corresponding handler function.

    Args:
        llm: An LLMClient instance for the classification step.
        confidence_threshold: Minimum confidence to use a route (else fallback).
        verbose: Whether to log routing decisions.
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        confidence_threshold: float = 0.6,
        verbose: bool = False,
    ):
        self.llm = llm or LLMClient(provider="openai")
        self.confidence_threshold = confidence_threshold
        self.verbose = verbose
        self.routes: dict[str, Route] = {}
        self._fallback_handler: Optional[Callable[[str], str]] = None
        self._routing_history: list[RoutingDecision] = []

    def add_route(self, route: Route):
        """Register a route."""
        self.routes[route.name] = route
        logger.debug(f"Registered route: {route.name}")

    def set_fallback(self, handler: Callable[[str], str]):
        """Set a fallback handler for when no route matches confidently."""
        self._fallback_handler = handler

    def run(self, query: str) -> RouterResult:
        """
        Classify the query and route to the appropriate handler.

        If classification confidence is below threshold, uses fallback.
        """
        if not self.routes:
            raise ValueError("No routes registered. Add routes with add_route().")

        # Step 1: Classify the query
        routing = self._classify(query)
        self._routing_history.append(routing)

        if self.verbose:
            print(f"  [Router] Category: {routing.category} ({routing.confidence:.0%})")
            print(f"  [Router] Reasoning: {routing.reasoning}")

        # Step 2: Check confidence and route
        fallback_used = False
        if routing.confidence < self.confidence_threshold or routing.category not in self.routes:
            logger.warning(
                f"Low confidence ({routing.confidence:.0%}) or unknown category "
                f"'{routing.category}'. Using fallback."
            )
            if self._fallback_handler:
                response = self._fallback_handler(query)
                fallback_used = True
            else:
                # No fallback — use the classified route anyway
                if routing.category in self.routes:
                    response = self.routes[routing.category].handler(query)
                else:
                    response = f"Unable to route query. Classified as '{routing.category}' but no handler found."
                    fallback_used = True
        else:
            route = self.routes[routing.category]
            logger.info(f"Routing to '{route.name}' handler")
            response = route.handler(query)

        return RouterResult(
            query=query,
            routing=routing,
            response=response,
            fallback_used=fallback_used,
        )

    def _classify(self, query: str) -> RoutingDecision:
        """Use the LLM to classify the query."""
        # Build category descriptions
        cat_lines = []
        for name, route in self.routes.items():
            cat_lines.append(f"- {name}: {route.description}")
        categories_str = "\n".join(cat_lines)

        prompt = f"Query to classify: {query}"
        system = CLASSIFIER_PROMPT.format(categories=categories_str)
        raw = self.llm.chat(prompt, system=system)
        if isinstance(raw, dict):
            raw = json.dumps(raw)

        # Parse classification
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)

        try:
            data = json.loads(cleaned)
            return RoutingDecision(
                query=query,
                category=data.get("category", "unknown"),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=data.get("reasoning", ""),
                raw_classification=raw,
            )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse classification: {e}")
            return RoutingDecision(
                query=query,
                category="unknown",
                confidence=0.0,
                reasoning=f"Parse error: {e}",
                raw_classification=raw,
            )

    def get_routing_accuracy(self) -> dict:
        """Return stats about routing decisions."""
        if not self._routing_history:
            return {"total": 0, "avg_confidence": 0.0}

        confidences = [r.confidence for r in self._routing_history]
        categories = {}
        for r in self._routing_history:
            categories[r.category] = categories.get(r.category, 0) + 1

        return {
            "total": len(self._routing_history),
            "avg_confidence": sum(confidences) / len(confidences),
            "category_distribution": categories,
        }
# updated: 2025-08-11
# updated: 2025-08-14
# updated: 2025-08-18c
# updated: 2025-08-25
# updated: 2025-08-28
# updated: 2025-12-15
# updated: 2026-01-16b
# updated: 2026-04-07d
