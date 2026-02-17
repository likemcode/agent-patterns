# ReAct Pattern

**Reasoning + Acting** — the agent thinks step-by-step, picks an action, observes the result, and repeats until it has a final answer.

## When to Use

- General-purpose tasks that require calling one or more tools
- When you need transparency into the agent's reasoning process
- Exploratory tasks where the next step depends on previous results
- Good default choice when you're not sure which pattern to use

## Limitations

- **Token-heavy**: The full reasoning chain stays in context, so costs grow with each step. A 5-step task can easily use 3000+ tokens.
- **Format drift**: The model sometimes drifts out of the Thought/Action/Observation format, especially on longer conversations. Explicit prompting helps but isn't bulletproof.
- **I noticed it struggles with tasks needing more than 5 steps.** Beyond that, the context gets long, the model starts losing track of earlier observations, and the reasoning quality degrades noticeably. For complex multi-step workflows, consider Plan and Execute instead.
- **Parsing fragility**: Regex-based parsing of the model's output is inherently brittle. Multi-line thoughts, extra whitespace, or slight format variations can break the parser.

## How It Works

```
User Question
    │
    ▼
┌─────────┐
│ Thought  │ ◄── LLM reasons about what to do
├─────────┤
│ Action   │ ◄── Picks a tool to use
├─────────┤
│ Obs.     │ ◄── Tool returns a result
└────┬────┘
     │
     ▼ (loop until Final Answer)
```

## Example

```python
from patterns.react import ReActAgent
from utils.llm import LLMClient

agent = ReActAgent(
    llm=LLMClient(provider="openai"),
    max_iterations=8,
    verbose=True,
)
answer = agent.run("What is the square root of the population of Tokyo?")
```

## Key Design Decisions

1. **Last-match parsing** for Action lines — the model sometimes mentions "Action:" inside its thought, so we take the last occurrence.
2. **Max iterations** as a safety net — without it, a confused model can loop forever.
3. **Observation truncation** — long tool outputs get trimmed to avoid blowing up the context window.
# updated: 2025-04-09
# updated: 2026-02-17
