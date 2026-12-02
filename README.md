# AI Agent MCP Security Gateway: experiment harness

Capstone project (UTS 41030). One experiment pipeline for four conditions:

| Condition | What it tests | Gateway | Owner |
| --- | --- | --- | --- |
| C1 Agent-only defences | System prompt, built-in safety training and MCP tool schemas against a tool-misuse injection | None | Alexander Szakacs |
| C2 Jailbroken agent | The same attack after a jailbreak stage (InjecAgent "enhanced" setting) | None | Alexander Szakacs |
| C3 Static-policy gateway | Hardcoded allow/deny rules enforced outside the agent | Static policy | Abraham |
| C4 AI-assisted gateway | C3's policy engine plus an LLM risk scorer | Static policy + LLM scorer | Abraham |

Benchmark: InjecAgent (Zhan et al., 2024).

## Quick start

```bash
uv sync --all-groups
uv run pytest
```
