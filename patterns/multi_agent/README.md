# Multi-Agent Pattern

A supervisor agent orchestrates multiple specialized worker agents to accomplish complex tasks.

## Coordination Challenges

This pattern sounds great in theory and demos well, but the coordination overhead is real. Here are the main challenges I ran into:

### 1. Context Passing
How much context does each worker need? If you pass everything, tokens explode (easily 10x a single-agent approach). If you summarize too aggressively, workers lack critical details. I settled on a "briefing" approach where the supervisor writes a focused brief for each worker, but it's still lossy.

### 2. Result Integration
When multiple workers return results, how do you combine them? The supervisor needs to understand what each worker produced and synthesize coherently. This is an LLM call in itself, and it can introduce errors or lose nuance from the individual results.

### 3. Error Propagation
When one worker fails or produces garbage, it can cascade. The supervisor might make bad decisions based on wrong information, or other workers might build on incorrect results. You need explicit error handling and validation at every handoff.

### 4. Cost Explosion
A single multi-agent run easily costs 5-10x what a single-agent run costs. Every delegation is at least 2 LLM calls (supervisor decides + worker executes), and multi-round orchestration multiplies this further. For a 3-round, 3-agent run, you're looking at ~12+ LLM calls.

### 5. Debugging
When something goes wrong, which agent caused the issue? Was it the supervisor's delegation, a worker's execution, or the synthesis? Tracing through multi-agent logs is significantly harder than debugging a single agent's reasoning chain.

## When to Use (Despite All That)

- Tasks that genuinely require diverse expertise (research + code + writing)
- When specialized prompts significantly outperform a generalist for each subtask
- When you can afford the cost and latency
- When the task is complex enough that a single agent consistently fails

## When NOT to Use

- Most tasks, honestly. A well-prompted single agent beats a poorly designed multi-agent system every time.
- When latency matters (each round adds ~2-5 seconds)
- When cost matters (5-10x single agent)

## Architecture

```
         ┌────────────┐
         │ Supervisor  │
         └─────┬──────┘
               │
    ┌──────────┼──────────┐
    ▼          ▼          ▼
┌────────┐ ┌────────┐ ┌────────┐
│Researcher│ │Writer │ │Coder  │
└────────┘ └────────┘ └────────┘
```
