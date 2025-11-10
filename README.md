# Agent Patterns

Collection of AI agent patterns I've been exploring. Each pattern is implemented in Python with notes on when to use it and what I learned.

I started this repo in March 2025 after getting frustrated with the lack of practical, no-nonsense examples of agent architectures. Most tutorials either hand-wave over the hard parts or wrap everything in a framework that hides what's actually happening. Every pattern here is implemented from scratch using raw API calls so I could actually understand what's going on under the hood.

## Patterns

| Pattern | Description | Complexity | Best For |
|---------|-------------|------------|----------|
| [ReAct](patterns/react/) | Reasoning + Acting loop. The agent thinks step-by-step, picks an action, observes the result, and repeats. | Medium | General-purpose tasks requiring tools |
| [Tool Use](patterns/tool_use/) | Function-calling agent using native API tool support instead of manual parsing. | Low | When you need reliable tool invocation |
| [Chain of Thought](patterns/chain_of_thought/) | Prompting the model to reason step-by-step before answering. | Low | Math, logic, complex reasoning |
| [Reflection](patterns/reflection/) | Agent reviews its own output, critiques it, and retries if needed. | Medium | Code generation, writing tasks |
| [Router](patterns/router/) | Classifies the query and dispatches to a specialized sub-agent. | Medium | Multi-domain assistants |
| [Plan and Execute](patterns/plan_and_execute/) | Separates planning from execution — makes a plan first, then works through it. | High | Complex multi-step tasks |
| [Multi-Agent](patterns/multi_agent/) | Multiple specialized agents coordinated by a supervisor. | High | Large-scale tasks needing diverse skills |

## Project Structure

```
agent-patterns/
├── utils/
│   ├── llm.py          # LLM client wrapper (OpenAI + Anthropic)
│   └── tools.py         # Shared tool definitions
├── patterns/
│   ├── react/           # ReAct pattern
│   ├── tool_use/        # Native function calling
│   ├── chain_of_thought/# CoT prompting
│   ├── reflection/      # Self-critique loop
│   ├── router/          # Query routing
│   ├── plan_and_execute/ # Plan then execute
│   └── multi_agent/     # Multi-agent orchestration
├── benchmarks/          # Benchmark runner and results
├── tests/               # Pytest test suite
├── examples/            # End-to-end example applications
├── JOURNAL.md           # Learning journal
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

You'll need API keys set as environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Running Examples

```bash
# Research assistant (router + react)
python examples/research_assistant.py "What caused the 2008 financial crisis?"

# Code reviewer (reflection pattern)
python examples/code_reviewer.py path/to/file.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Running Benchmarks

```bash
python benchmarks/benchmark_runner.py --patterns all --tasks math,research,code
```

## What I Learned

The biggest takeaway from building all of these: **simpler is almost always better**. The ReAct pattern handles 80% of use cases. Multi-agent orchestration sounds cool but the coordination overhead is real and debugging is painful. Start with the simplest pattern that could work and only add complexity when you have evidence you need it.

See [JOURNAL.md](JOURNAL.md) for the full story of how my thinking evolved.

## License

MIT — use whatever you find useful.
# updated: 2025-10-20
# updated: 2025-10-23
# updated: 2025-11-10
