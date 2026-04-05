# Learning Journal

Personal notes on my journey building AI agent patterns from scratch.

---

### Mar 15, 2025 — Starting out with ReAct

Started with a basic ReAct loop. Way harder than I thought to get the parsing right. The model keeps drifting out of the Thought/Action/Observation format, especially on longer conversations. Tried a few prompt variations — being very explicit about the format helps, but it's not bulletproof. The regex parsing feels fragile. Going to keep iterating.

### Mar 22, 2025 — Parsing nightmares

Spent two hours debugging why the ReAct agent was failing silently. Turns out multi-line thoughts break my regex because I was using `re.match` instead of `re.search` with `re.DOTALL`. Also the model sometimes puts "Action:" inside its thought, which my parser picks up as the actual action. Added some heuristics to only match the *last* Action: line in the response. Still not great, but workable.

### Mar 29, 2025 — First working agent

Got the ReAct agent actually completing a task end-to-end for the first time! Asked it to "find the population of Tokyo and convert it to binary" and it correctly used the search tool, extracted the number, then used the calculator. Took 4 iterations of the loop. The token usage is concerning though — about 3000 tokens for what should be a simple task. Need to think about context management.

### Apr 3, 2025 — Tool use is a game changer

Discovered that OpenAI's function calling is way more reliable than my manual JSON parsing approach. The key insight is that when you use native tool_calls, the model has been specifically fine-tuned to produce valid JSON for tool arguments. My hand-rolled approach was getting maybe 85% valid JSON. Native function calling is essentially 100%. Feels obvious in hindsight. Going to build a dedicated tool-use agent alongside the ReAct one.

### Apr 12, 2025 — ReAct vs Tool Use

Interesting comparison emerging. ReAct is more transparent — you can see the model's reasoning. But the tool-use pattern is more reliable for actually getting things done. ReAct also tends to "think out loud" too much, burning tokens. I think the ideal is probably using native function calling for tool invocation but keeping the explicit reasoning step from ReAct.

### Apr 25, 2025 — Tests are saving me

Added pytest tests for the ReAct agent using mocked LLM responses. Already caught three bugs I didn't know about: (1) the agent loops forever if the model doesn't produce a Final Answer, (2) tool errors aren't being fed back into the prompt correctly, (3) the observation truncation was cutting off mid-word. Tests aren't glamorous but they're essential. Added a max_iterations safeguard.

### May 10, 2025 — Building the tool registry

Refactored tools into a proper registry system. Each tool has a name, description, parameter schema, and execute function. The schema gets serialized into the prompt (for ReAct) or passed as function definitions (for tool use). This makes it trivial to add new tools. Feels like a proper foundation now.

### May 24, 2025 — Chain of thought experiments

Started implementing chain-of-thought prompting. This one is deceptively simple — just add "Let's think step by step" to the prompt. But the results are significant. Tested on 50 math word problems from GSM8K: CoT got 82% vs 61% without. The interesting thing is it doesn't help with everything. Factual recall questions actually get slightly worse with CoT, probably because the model overthinks and second-guesses itself.

### Jun 8, 2025 — First benchmarks

Built a benchmark runner to compare patterns systematically. Early results are surprising. For straightforward factual questions, plain prompting beats everything else. For math, CoT wins. For tasks requiring external data, ReAct and tool-use are neck and neck. The overhead of planning (plan-and-execute) only pays off for tasks with 3+ steps. Going to need a bigger test suite to be confident in these numbers.

### Jun 21, 2025 — Reflection pattern works better than expected

Implemented the reflection pattern — agent generates output, then a "critic" reviews it and suggests improvements, then the agent revises. Tested it on code generation tasks and it caught real bugs about 40% of the time on the first review pass. The most common catches: off-by-one errors, missing edge cases, and incorrect return types. Two review passes seems to be the sweet spot — after that you get diminishing returns and sometimes the critic starts introducing new problems.

### Jul 14, 2025 — Router architecture

Built a router agent that classifies incoming queries and dispatches to specialized sub-agents. The classification step adds about 200ms of latency and ~500 tokens of overhead. The tradeoff is worth it when you have very different task types — a math question shouldn't go through the same pipeline as a creative writing request. But for a narrow-domain assistant, skip the router and use a single well-prompted agent. Routing accuracy is around 94% with a well-crafted system prompt.

### Aug 5, 2025 — Plan and execute

This pattern is my favorite conceptually but the hardest to get right. The idea: make a plan first, then execute each step. The problem: plans go stale. If step 3 reveals that step 4 is impossible, you need to replan. I added a "replanning" check after each step where the agent evaluates if the plan still makes sense. This helps but adds cost. Best for well-defined multi-step workflows like "research X, summarize findings, draft email."

### Sep 2, 2025 — Multi-agent coordination

Started building the multi-agent orchestrator. A supervisor agent delegates to worker agents (researcher, writer, coder, etc). The hard part is message passing — how much context does each worker need? If you pass everything, tokens explode. If you summarize, you lose detail. I settled on a "briefing" approach where the supervisor writes a focused brief for each worker based on the current state. Still feels fragile.

### Oct 18, 2025 — Honest assessment after 7 months

Stepping back to evaluate what actually works. My honest ranking for most use cases:
1. Tool use (native function calling) — reliable, simple, good enough
2. ReAct — good when you need transparency, decent for complex reasoning
3. Reflection — genuine quality improvement for generation tasks
4. Chain of thought — free performance boost for reasoning, no downside
5. Router — worth it only if you have 3+ distinct task types
6. Plan and execute — good for complex workflows, overkill for most things
7. Multi-agent — impressive demos, painful in production

The gap between #1 and #7 in terms of reliability and debuggability is massive.

### Nov 9, 2025 — Examples that actually work

Built two end-to-end examples. The research assistant combines routing with ReAct — router classifies the question type, then the appropriate ReAct agent handles it with relevant tools. Works surprisingly well for a ~300 line implementation. The code reviewer uses reflection — generates review comments, then critiques its own review for false positives. Reduced false positive rate from ~30% to ~12%.

### Dec 3, 2025 — Benchmark results are in

Ran comprehensive benchmarks across all patterns. Full results in benchmarks/results.md. The headline: there's no universally best pattern. Task type matters more than anything. But if I had to pick one pattern for a general-purpose assistant, it'd be tool use with a ReAct-style reasoning step bolted on. Gets you 90% of the benefit with 50% of the complexity.

### Jan 15, 2026 — Refactoring the LLM client

The utils/llm.py wrapper was getting messy. Refactored to cleanly support both OpenAI and Anthropic with a unified interface. Added proper retry logic with exponential backoff, token counting, and cost tracking. The cost tracking has been eye-opening — some of my multi-agent runs were burning $0.50+ per query. Optimization matters.

### Feb 8, 2026 — Anthropic vs OpenAI for agents

After running both extensively: GPT-4o is better at following strict output formats (good for ReAct parsing). Claude is better at nuanced reasoning and catches more edge cases in the reflection pattern. For function calling they're roughly equal. Cost-wise, Claude Sonnet is the sweet spot for most agent tasks — good enough reasoning at a fraction of GPT-4o's cost.

### Feb 22, 2026 — Context window management

Finally tackled context window management properly. For long-running agents, you need a strategy. I implemented three: (1) sliding window — drop oldest messages, (2) summarization — periodically summarize the conversation, (3) hybrid — keep the system prompt and last N turns, summarize the rest. Option 3 works best. Summarization-only loses important details. Sliding window can drop critical early context.

### Mar 10, 2026 — Code reviewer example is solid

Polished the code reviewer example. It now: reads a file, generates review comments with specific line numbers, self-critiques for false positives, and outputs a clean report. Tested it on 20 Python files with known bugs — it found 73% of the bugs and the false positive rate after reflection is about 15%. Not perfect but genuinely useful as a first pass.

### Mar 28, 2026 — One year in

A year of building agent patterns. My biggest lessons:
1. Start simple. Always.
2. Test with mocked responses — real API calls in tests are slow and flaky.
3. Token costs add up fast with multi-step patterns. Track them.
4. The "right" pattern depends entirely on the task. There is no silver bullet.
5. Parsing is the most annoying part. Use native function calling when possible.
6. Agents fail in creative and unexpected ways. Build in safeguards.
7. A well-prompted single agent beats a poorly designed multi-agent system every time.

### Apr 5, 2026 — Final benchmark update

Updated all benchmarks with latest model versions. The patterns themselves hold up well — the relative rankings haven't changed much even as base model capabilities improve. Better models make every pattern better, but the gap between simple and complex patterns narrows. I think in another year, a single well-prompted agent might match multi-agent systems for most tasks.
# updated: 2025-04-28
# updated: 2025-05-24
# updated: 2025-06-21
# updated: 2025-07-21
# updated: 2025-07-28
# updated: 2025-08-21
# updated: 2025-09-24
# updated: 2025-10-30
# updated: 2025-11-20
# updated: 2025-11-24
# updated: 2025-12-10
# updated: 2025-12-18
# updated: 2026-01-27
# updated: 2026-01-30
# updated: 2026-02-03
# updated: 2026-02-08
# updated: 2026-02-26
# updated: 2026-03-10
# updated: 2026-03-22
# updated: 2026-03-28
# updated: 2026-04-05
