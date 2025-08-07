# Router Pattern

Classifies incoming queries and dispatches to specialized sub-agents.

## The Core Tradeoff: Routing Accuracy vs Latency

The classification step adds approximately:
- **200ms latency** (one additional LLM call before the actual work starts)
- **~500 tokens** of overhead per query

Is it worth it? Depends on how many routes you have:

| Routes | Routing Accuracy | Worth It? |
|--------|-----------------|-----------|
| 2      | ~97%            | Probably not — just use a good system prompt |
| 3-4    | ~94%            | Yes, if the domains are distinct |
| 5-7    | ~89%            | Yes, definitely |
| 8+     | ~82%            | Yes, but consider hierarchical routing |

With a well-crafted system prompt for the classifier, I'm seeing about 94% routing accuracy with 4 categories. The 6% misroutes are mostly ambiguous queries that could legitimately go to multiple categories.

## When to Use

- When you have 3+ distinct task types with different handling needs
- When specialized agents significantly outperform a generalist
- When you want to control which tools/models each task type has access to

## When NOT to Use

- Narrow-domain assistants (single purpose = no routing needed)
- When the extra 200ms latency is unacceptable
- When categories overlap heavily (the classifier will struggle)

## Architecture

```
User Query
    │
    ▼
┌───────────┐
│ Classifier│ ──► "math" ──► Math Agent (CoT)
│           │ ──► "research" ──► Research Agent (ReAct + tools)
│           │ ──► "code" ──► Code Agent (Reflection)
│           │ ──► "general" ──► General Agent (direct)
└───────────┘
```

## Optimization Tips

1. **Keyword pre-routing**: For obvious cases (query contains "calculate"), skip the LLM classifier
2. **Confidence threshold**: Route to fallback when confidence is low rather than guessing wrong
3. **Hierarchical routing**: For many categories, classify into groups first, then sub-classify
