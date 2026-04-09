# Benchmark Results

Last updated: December 2025

Tested with GPT-4o and Claude 3.5 Sonnet across 50 questions per category.

## Overall Accuracy by Pattern

| Pattern | Math | Research | Coding | Multi-Step | Average |
|---------|------|----------|--------|------------|---------|
| **Tool Use** | 74% | 88% | 71% | 82% | **79%** |
| **ReAct** | 72% | 86% | 68% | 80% | **77%** |
| **Chain of Thought** | **82%** | 78% | 64% | 70% | **74%** |
| **Reflection** | 70% | 76% | **78%** | 68% | **73%** |
| **Plan and Execute** | 68% | 82% | 72% | **84%** | **77%** |
| **Multi-Agent** | 66% | **90%** | 76% | 78% | **78%** |
| Direct (baseline) | 61% | 82% | 58% | 52% | **63%** |

## Key Takeaways

1. **No single pattern wins everything.** Task type matters more than pattern choice.

2. **Chain of Thought dominates math** — 82% vs 61% baseline. The step-by-step reasoning prevents the model from making logical leaps that seem plausible but are wrong.

3. **Tool Use and ReAct are neck-and-neck** for tasks requiring external data. Tool Use is slightly more reliable due to native function calling.

4. **Reflection shines on coding tasks** — the self-critique catches bugs that a single pass misses. 78% vs 58% baseline.

5. **Plan and Execute wins multi-step tasks** — 84% vs 52% baseline. The upfront planning prevents the agent from going down dead ends.

6. **Multi-Agent has the highest ceiling** for research tasks (90%) but also the highest cost and complexity.

## Average Token Usage Per Query

| Pattern | Avg Input Tokens | Avg Output Tokens | Avg Cost |
|---------|-----------------|-------------------|----------|
| Direct | 150 | 200 | $0.003 |
| Chain of Thought | 200 | 500 | $0.007 |
| Tool Use | 800 | 400 | $0.014 |
| ReAct | 1200 | 600 | $0.021 |
| Reflection | 1500 | 1200 | $0.032 |
| Plan and Execute | 2000 | 1000 | $0.035 |
| Multi-Agent | 4000 | 2500 | $0.078 |

## Average Latency

| Pattern | Avg Latency |
|---------|-------------|
| Direct | 1.2s |
| Chain of Thought | 2.1s |
| Tool Use | 3.8s |
| ReAct | 5.2s |
| Reflection | 7.4s |
| Plan and Execute | 8.1s |
| Multi-Agent | 14.3s |

## Recommendations

- **General purpose**: Tool Use — best reliability-to-cost ratio
- **Math/Logic**: Chain of Thought — significant accuracy boost for minimal cost
- **Code generation**: Reflection — catches real bugs
- **Complex workflows**: Plan and Execute — structured approach pays off
- **Research**: ReAct with search tools — good balance of cost and quality
- **Multi-domain**: Router + specialized agents — only if you have 3+ distinct domains
# updated: 2025-09-18b
# updated: 2025-11-13
# updated: 2025-11-17
# updated: 2026-04-02
# updated: 2026-04-09
