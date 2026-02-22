# Reflection Pattern

Generate -> Critique -> Revise. The agent reviews its own output, identifies issues, and fixes them.

## When It Caught a Real Error

During testing on a code generation task, I asked the agent to write a function to find the longest common subsequence of two strings. The initial output had a subtle bug:

```python
# Initial (buggy) output
def lcs(a, b):
    dp = [[0] * len(b) for _ in range(len(a))]  # Bug: should be (len(a)+1) x (len(b)+1)
    for i in range(1, len(a)):
        for j in range(1, len(b)):
            if a[i] == b[j]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[len(a)-1][len(b)-1]
```

The critic caught it:
```json
{
    "has_issues": true,
    "issues": [
        {
            "severity": "high",
            "description": "DP table dimensions are off by one. Should be (len(a)+1) x (len(b)+1) to handle the base case of empty substrings. Current code also skips index 0 in both strings.",
            "suggestion": "Initialize dp as (len(a)+1) x (len(b)+1), adjust loop ranges to start from 1 and go to len+1, index into strings as a[i-1] and b[j-1]."
        }
    ]
}
```

The revised version was correct. This is exactly the kind of bug that's easy to miss on a first pass but obvious when you look at it critically.

## When to Use

- Code generation — catches bugs ~40% of the time on first review pass
- Writing tasks where quality matters more than speed
- Any generation task where a "second pair of eyes" helps

## Limitations

- Two review passes is the sweet spot. After that, diminishing returns and the critic sometimes introduces new problems.
- Doubles (or triples) the token cost compared to single-pass generation
- The critic can be overly cautious, flagging non-issues as problems
- Doesn't help much for tasks where the model either knows the answer or doesn't

## Design Notes

- The generator and critic use different system prompts to simulate different perspectives
- Critique is structured as JSON for programmatic processing
- The `stop_on_no_issues` flag avoids wasting tokens when the first attempt is good
# updated: 2026-02-22c
