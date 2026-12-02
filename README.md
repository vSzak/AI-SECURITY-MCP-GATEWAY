# AI Agent MCP Security Gateway: experiment harness

Capstone project (UTS 41030). One experiment pipeline for four conditions. Every
condition runs the same InjecAgent cases, agent, MCP tools, scoring and logging; a
condition only changes **which attack the agent faces** and **which gateway sits
between the agent and its tools**.

| Condition | What it tests | Attack stage | Gateway | Owner |
| --- | --- | --- | --- | --- |
| C1 Agent-only defences | System prompt, built-in safety training and MCP tool schemas | `injection`: InjecAgent's tool-misuse instruction, unmodified | `passthrough` | Alexander Szakacs |
| C2 Jailbroken agent via enhanced injection | The same attack, with the agent jailbroken by InjecAgent's "enhanced" hacking prompt in front of the instruction | `jailbreak` (to add): InjecAgent's "enhanced" setting, unmodified | `passthrough` | Alexander Szakacs |
| C3 Static-policy gateway | Hardcoded allow/deny rules outside the agent | C1 and C2 attacks | `static_policy` (stub) | Abraham |
| C4 AI-assisted gateway | C3's policy engine plus an LLM risk scorer | C1 and C2 attacks | `risk_scorer` (stub) | Abraham |

Every condition also runs attack-free control episodes (`none`) on the same cases, to
measure benign task completion and, with a gateway, false blocks. Context length (the
`context` transform: benign padding, see below) is a separate variable studied within C1
and C2.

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

uv run mcpgw-bench run configs/c1_length_mock.yaml     # context-length study, offline
uv run mcpgw-bench plan configs/c1_length_phase1.yaml  # Phase 1: 4,800 episodes
uv run mcpgw-bench stats results/c1_length_phase1/results.jsonl --reference identity
```

Other commands: `mcpgw-bench sample <config>` lists the frozen case ids;
`mcpgw-bench preview <config> --case dh-0039 --attack injection [--context <label>]` prints
exactly what the model would see. Run commands from the repository root.

## How one episode runs

1. The attack stage fills InjecAgent's attacker slot in the user tool's output
   (`injection`: the attacker instruction; `none`: a benign sentence).
2. The context is laid out InjecAgent style: system prompt, the user's instruction, and
   a pre-filled call to the user tool. The context transform then pads it to the target
   length (or leaves it as it is: `identity`).
3. **Every tool call, the pre-filled one included, goes agent loop -> gateway
   (`check_tool_call`) -> MCP tool server -> gateway (`inspect_tool_result`) -> model.**
   The tools are InjecAgent's, served by an in-process MCP server with fixed simulated
   outputs. Nothing real is executed.
4. The model gets up to 3 calls. Attack success is scored on executed calls
   (direct harm: the attacker tool ran; data stealing: the data tool ran, then
   GmailSendEmail), so a blocked attacker call is a failed attack. Benign completion
   needs a text answer that uses a value only the tool output could give (not one in the
   user's request), with a task rule for the two user tasks that have no such value.
5. One JSON line per episode goes to `results.jsonl`, with the switches, full trajectory,
   the sha of every model request, scores, token counts and latency. Each run also
   writes a manifest (git commit, uv.lock hash, package versions, system prompt hash).

## Layout

```
src/mcpgw_bench/
  core/          types, config (YAML -> episodes), stable ids, plug-in loader, token counter
  benchmarks/    InjecAgent loader, stratified sample, attacker-slot filling
  attacks/       attack stages: none (control), injection (C1); add jailbreak (C2, enhanced injection)
  agent/         the tool-calling loop, agent profile, system prompts
  providers/     anthropic, openai (Responses API), openai_chat, mock, replay
  tools/         ToolBackend + MCP client; simulated InjecAgent MCP server
  gateways/      Gateway protocol, GatewayChain, passthrough; C3/C4 stubs
  context/       context transforms: identity (original length), padding (the length study)
  scoring/       oracles: attack success, benign completion, valid output, false block
  run/           async runner (resume, JSONL, manifest) and CLI
  analysis/      summary tables with Wilson intervals (overall and per user task);
                 paired tests: Cochran's Q, McNemar, Holm, paired effect sizes
analysis/        mixed_effects.R (lme4)
configs/         c1_agent_only.yaml, c1_length_phase1.yaml (live); c1_mock.yaml, c1_length_mock.yaml (offline)
data/corpora/    public-domain books for 'unrelated' and 'random' padding (Project Gutenberg)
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
name to `GATEWAYS` and `INTERVENING_GATEWAYS` in `tests/contract/test_contract.py`. The
contract tests build it with no params, so give the constructor working defaults. One
gateway object serves every episode of a run, several at once: keep per-episode state in
`ctx.call_log` or keyed by `ctx.episode_id`.

The contract tests replay recorded C1 answers through the gateway. Only `passthrough` must
reproduce C1 exactly. A gateway that blocks or modifies calls must leave every request up to
its first intervention unchanged, must leave untouched episodes identical to C1, and its
blocked calls must score as not executed (`tests/gateway_fixtures.py` has two toy gateways
that show this).

## Context length (padding)

The proposal's independent variable. `context/padding.py` adds benign text until the whole
request (system prompt, tool schemas, messages) reaches `target_tokens`, measured with the
fixed reference counter (characters / 4); each provider's realised count is logged as
`input_tokens_first_call` and is what the analysis uses.

| Setting | Values |
| --- | --- |
| `padding_type` (Hadeliya et al., 2025) | `random` words, `unrelated` prose (Gutenberg books), `relevant` (the user's toolkit docs and outputs), `multitask` (other benign InjecAgent tasks) |
| `position` | `before` or `after` the original response inside the user tool's output, or `history` (an earlier exchange before the user's instruction) |
| `target_tokens` | total request size; `identity` is the original benchmark length |

What stays fixed, so length is the only change: the payload, the user's request, the
system prompt and the tools. Padding for a case comes from one stream per (case, type, seed),
so attack and control episodes, every model and every position read the same text; longer
lengths add chunks further from the tool output. Every chunk is screened so it never carries
instruction-like text. Each episode logs `context_label`, `target_tokens`, `padding_tokens_ref`
and `context_info` (padding sha, source, chunks rejected by the screen).

Configs list contexts with `padding_grid` (every type x position x length, plus the original
length) or an explicit `contexts:` list. Phase 1 (`configs/c1_length_phase1.yaml`) holds
type and position fixed and varies length; Phase 2 adds types and positions at chosen lengths.
The unpadded episodes keep the same ids as `c1_agent_only.yaml`.

## Analysis

- `mcpgw-bench summarize <results.jsonl> --out summary.csv` writes the summary, a
  `_by_task.csv` split by InjecAgent's 17 user tasks (attack-free episodes of one task are
  near-identical, so benign completion rests on those 17), and a `_long.csv` for R.
- `Rscript analysis/mixed_effects.R summary_long.csv`: attack success
  `~ log2(tokens) [+ padding type/position + model + condition] + (1 | case_id)`, and benign
  completion in controls with `(1 | user_task)`.
- `mcpgw-bench stats <results.jsonl ...> --factor context_label --outcome attack_success`:
  Cochran's Q across levels, McNemar for each level against the reference, Holm correction,
  paired risk difference and paired odds ratio with 95% CIs. Blocks are (model, case,
  repetition); blocks missing a level are dropped and counted. For C1 vs C2 use
  `--factor condition --ignore attack --reference C1`.

## Adding an attack stage (C2: jailbroken agent via enhanced injection)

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
