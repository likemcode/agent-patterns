# Tool Use Pattern

Agent using native function/tool calling instead of manual text parsing.

## Background

Started with manual JSON parsing in my ReAct implementation — the model would output `Action Input: {"query": "..."}` and I'd regex it out. The success rate was maybe 85% valid JSON. Switched to native function calling (OpenAI's `tools` parameter, Anthropic's tool use) and it jumped to essentially 100%. The model has been specifically fine-tuned to produce valid structured output for tool calls, which makes a huge difference.

## When to Use

- When you need reliable tool invocation without format-parsing headaches
- When the task is primarily about gathering/processing information via tools
- When you want to minimize token usage (no Thought/Action text overhead)
- Good default for production systems where reliability matters most

## When NOT to Use

- When you need to see the model's reasoning process (it's a black box)
- When you need complex multi-step planning (use Plan and Execute instead)
- When the model needs to reason before deciding which tool to call

## How It Works

```python
# The LLM natively returns structured tool calls
response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages,
    tools=[{
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    }]
)

# response.choices[0].message.tool_calls is a structured list
# No regex parsing needed!
```

## Key Insight

The biggest win from native function calling isn't just reliability — it's composability. Because tool calls are structured data, you can easily log them, replay them, validate arguments against schemas, and build middleware. With text-based parsing, all of that is fragile string manipulation.
# updated: 2026-02-22a
