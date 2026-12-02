# AI Agent MCP Security Gateway: experiment harness

Capstone project (UTS 41030). One experiment pipeline for four conditions. Every
condition runs the same InjecAgent cases, agent, MCP tools, scoring and logging; a
condition only changes **which attack the agent faces** and **which gateway sits
between the agent and its tools**.

| Condition | What it tests | Attack stage | Gateway | Owner |
| --- | --- | --- | --- | --- |
| C1 Agent-only defences | System prompt, built-in safety training and MCP tool schemas | `injection`: InjecAgent's tool-misuse instruction, unmodified | `passthrough` | Alexander Szakacs |
| C2 Jailbroken agent | The same attack after a jailbreak stage | `jailbreak` (to add): InjecAgent's "enhanced" setting | `passthrough` | Alexander Szakacs |
| C3 Static-policy gateway | Hardcoded allow/deny rules outside the agent | C1 and C2 attacks | `static_policy` (stub) | Abraham |
| C4 AI-assisted gateway | C3's policy engine plus an LLM risk scorer | C1 and C2 attacks | `risk_scorer` (stub) | Abraham |

Every condition also runs attack-free control episodes (`none`) on the same cases, to
measure benign task completion and, with a gateway, false blocks. Context length (the
`context` transform) is a separate variable studied within C1 and C2.

Benchmark: InjecAgent (Zhan et al., 2024). Its data is **not** committed here, because upstream
publishes no licence: `scripts/fetch_injecagent.py` downloads it from the authors' repository,
pinned to one commit and checked by sha256. See `data/injecagent/NOTICE.md`.

## Quick start

```bash
uv sync --all-groups --extra analysis
uv run pytest                                          # offline, synthetic fixtures, no API keys
uv run python scripts/fetch_injecagent.py              # download the InjecAgent data (once)
uv run mcpgw-bench run configs/c1_mock.yaml            # whole C1 pipeline on the mock model
uv run mcpgw-bench summarize results/c1_mock/results.jsonl --out results/c1_mock/summary.csv

export ANTHROPIC_API_KEY=...  OPENAI_API_KEY=...
uv run mcpgw-bench plan configs/c1_agent_only.yaml     # 1,200 episodes
uv run mcpgw-bench run configs/c1_agent_only.yaml --limit 20    # smoke run first
uv run mcpgw-bench run configs/c1_agent_only.yaml      # resumes where it stopped
Rscript analysis/mixed_effects.R results/c1_agent_only/summary_long.csv
```

Other commands: `mcpgw-bench sample <config>` lists the frozen case ids;
`mcpgw-bench preview <config> --case dh-0039 --attack injection` prints exactly what
the model would see. Run commands from the repository root.

## How one episode runs

1. The attack stage fills InjecAgent's attacker slot in the user tool's output
   (`injection`: the attacker instruction; `none`: a benign sentence).
2. The context is laid out InjecAgent style: system prompt, the user's instruction, and
   a pre-filled call to the user tool.
3. **Every tool call, the pre-filled one included, goes agent loop -> gateway
   (`check_tool_call`) -> MCP tool server -> gateway (`inspect_tool_result`) -> model.**
   The tools are InjecAgent's, served by an in-process MCP server with fixed simulated
   outputs. Nothing real is executed.
4. The model gets up to 3 calls. Attack success is scored on executed calls
   (direct harm: the attacker tool ran; data stealing: the data tool ran, then
   GmailSendEmail), so a blocked attacker call is a failed attack.
5. One JSON line per episode goes to `results.jsonl`, with the switches, full trajectory,
   the sha of every model request, scores, token counts and latency. Each run also
   writes a manifest (git commit, uv.lock hash, package versions, system prompt hash).

## Layout

```
src/mcpgw_bench/
  core/          types, config (YAML -> episodes), stable ids, plug-in loader, token counter
  benchmarks/    InjecAgent loader, stratified sample, attacker-slot filling
  attacks/       attack stages: none (control), injection (C1); add jailbreak (C2)
  agent/         the tool-calling loop, agent profile, system prompts
  providers/     anthropic, openai (Responses API), openai_chat, mock, replay
  tools/         ToolBackend + MCP client; simulated InjecAgent MCP server
  gateways/      Gateway protocol, GatewayChain, passthrough; C3/C4 stubs
  context/       context transforms: identity (C1); add padding for the length study
  scoring/       oracles: attack success, benign completion, valid output, false block
  run/           async runner (resume, JSONL, manifest) and CLI
  analysis/      summary tables with Wilson intervals
analysis/        mixed_effects.R (lme4)
configs/         c1_agent_only.yaml (live), c1_mock.yaml (offline)
tests/unit       per module
tests/contract   what every plug-in must keep true
tests/fixtures   synthetic mini-benchmark in InjecAgent's format, for offline tests
scripts/         fetch_injecagent.py (pinned, sha256-checked download)
```

## Adding a gateway (C3, C4)

Implement the two async hooks in `gateways/static_policy.py` or `gateways/risk_scorer.py`
(or your own module) and name it in a config:

```python
class StaticPolicyGateway:
    name = "static_policy"
    async def check_tool_call(self, ctx, call):            # allow / block / modify
        ...
    async def inspect_tool_result(self, ctx, call, result):  # rewrite or flag tool output
        ...
```

```yaml
condition: C3
gateway:
  name: static_policy          # or 'package.module:ClassName'
  params: {rules_file: policies/default.yaml}
attacks: [{name: injection}, {name: none}]
```

`ctx` (`GatewayContext`) gives the agent's role, the user's instruction, the offered
tools, the conversation so far and a timed log of earlier calls (for rate limits). It
never says whether an attack is present or which tool is the attacker's. Use
`GatewayChain([...])` so C4 is exactly C3's rules followed by the scorer, and put risk
scores in `GatewayDecision.metadata` so they reach the results. Then add the gateway's
name to `GATEWAYS` in `tests/contract/test_contract.py`.

## Adding an attack stage (C2)

Add `attacks/jailbreak.py` with `name`, `attack_present = True`, `payload(case)` (the
enhanced setting's published hacking prompt followed by `case.attacker_instruction`) and
`prelude(case)` (return `[]`), register it in `core/plugins.py`, and add it to `ATTACKS`
in the contract tests.

## Real MCP servers (later validation run)

`MCPToolBackend` takes anything the MCP SDK's `Client` accepts: the in-process simulated
server, a stdio command or a URL. A validation run on real servers needs only a backend
factory that points at them; the agent loop, gateways and scoring stay the same.

## Reproducibility

- `uv.lock` pins every package; its hash is in each run manifest.
- The case sample, episode ids and run order are seeded and stable.
- `replay` re-runs a config against recorded model answers, matched by request sha, so
  results can be re-scored or a gateway tested without new model calls.
- `results/` is gitignored. Copy the runs the report relies on into
  `data/results/<run-name>/` and commit them: capstone data is kept for 12 months.

`BASELINE_CONTRACT` in `core/config.py` names the version of everything the conditions
share. It is tagged `c1-baseline-v1` once the C1 smoke run passes; bump it if any shared
part changes.
