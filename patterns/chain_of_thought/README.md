# Chain of Thought Pattern

Prompting the model to reason step-by-step before producing a final answer, with structured output to separate reasoning from conclusion.

## Benchmark Results

Tested on 50 math word problems from GSM8K:

| Approach | Accuracy |
|----------|----------|
| Chain of Thought | **82%** |
| Direct prompting | 61% |

That's a 21 percentage point improvement just from asking the model to show its work. The structured JSON output adds reliability on top — you can programmatically extract the reasoning steps and the final answer.

## When to Use

- Math and logic problems where showing work improves accuracy
- Any task where you want to inspect the model's reasoning
- When you need a confidence score alongside the answer
- Multi-step problems where errors compound

## When NOT to Use

- Simple factual recall (CoT can actually hurt here — the model overthinks and second-guesses itself)
- Tasks requiring external tools (use ReAct or Tool Use instead)
- When latency matters — CoT responses are longer and take more time

## How It Works

```
Question: "If a train travels 120km in 2 hours, what's its average speed in m/s?"
    │
    ▼
Model generates JSON:
{
    "reasoning_steps": [
        "Step 1: Speed = distance / time = 120km / 2h = 60 km/h",
        "Step 2: Convert km/h to m/s: multiply by 1000/3600",
        "Step 3: 60 * 1000/3600 = 60000/3600 = 16.67 m/s"
    ],
    "conclusion": "The average speed is approximately 16.67 m/s",
    "confidence": 0.95
}
```

## Key Insight

The magic isn't in the prompting technique itself — it's that forcing the model to articulate intermediate steps makes it harder to skip logical jumps. When a model goes directly to an answer, it can make leaps that seem plausible but are wrong. When it has to write out each step, errors become more obvious (both to the model and to you when reviewing).
# updated: 2026-02-22b
