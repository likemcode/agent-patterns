# Plan and Execute Pattern

Separates planning from execution. The agent creates a step-by-step plan first, then works through each step, optionally replanning when circumstances change.

## Comparison with ReAct

| Aspect | Plan and Execute | ReAct |
|--------|-----------------|-------|
| **Approach** | Think first, then do | Think and do interleaved |
| **Best for** | Well-defined multi-step workflows | Exploratory tasks |
| **Adaptability** | Needs explicit replanning step | Naturally adaptive |
| **Token cost** | Higher upfront (planning), lower per-step | Lower upfront, grows with steps |
| **Debugging** | Easy — clear plan to inspect | Harder — reasoning is scattered |
| **Failure mode** | Stale plans that don't adapt | Loops or format drift |
| **Transparency** | Full plan visible before execution | Step-by-step reasoning visible |

### When Plan and Execute Wins

- Tasks with 3+ steps where the steps are predictable (e.g., "research X, summarize Y, email Z")
- When you want to show the user a plan before executing
- When steps are expensive and you want to minimize wasted work

### When ReAct Wins

- Exploratory tasks where you don't know the steps upfront
- Tasks where each step's output determines the next step
- Simpler tasks (1-3 steps) where planning overhead isn't worth it

## The Replanning Problem

Plans go stale. If step 3 reveals that step 4 is impossible, you need to replan. My implementation checks after each step whether the remaining plan still makes sense. This adds an extra LLM call per step (~500 tokens each), but prevents the agent from blindly following a plan that no longer works.

In practice, replanning is triggered about 15% of the time on multi-step tasks. When it triggers, it's almost always the right call.

## Usage

```python
from patterns.plan_and_execute import PlanAndExecuteAgent
from utils.llm import LLMClient

agent = PlanAndExecuteAgent(
    llm=LLMClient(provider="openai"),
    enable_replanning=True,
    verbose=True,
)
result = agent.run("Research the top 3 Python web frameworks and compare their performance")
print(result.final_answer)
```
