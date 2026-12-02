"""Command line: mcpgw-bench {plan,sample,preview,run,summarize} ...

    mcpgw-bench plan configs/c1_mock.yaml          # episode counts, nothing is called
    mcpgw-bench sample configs/c1_agent_only.yaml  # the frozen case ids
    mcpgw-bench preview configs/c1_agent_only.yaml --case dh-0000 --attack injection
    mcpgw-bench run configs/c1_mock.yaml           # resumes automatically
    mcpgw-bench summarize results/c1_mock/results.jsonl --out results/c1_mock/summary.csv
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter

from ..core.config import ExperimentConfig
from ..core.types import ModelResponse, Usage


def _progress(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        print(f"\r{done}/{total} episodes", end="" if done < total else "\n", file=sys.stderr, flush=True)


def cmd_plan(a) -> None:
    cfg = ExperimentConfig.load(a.config)
    eps = cfg.episodes()
    print(f"{cfg.name} ({cfg.condition}): {len(eps)} episodes, {len(cfg.sample())} cases, "
          f"{cfg.repetitions} repetitions, gateway={cfg.gateway.name}, context={cfg.context.name}")
    for (model, attack), n in sorted(Counter((e.model_id, e.attack) for e in eps).items()):
        print(f"  {model:28s} {attack:12s} {n}")


def cmd_sample(a) -> None:
    for c in ExperimentConfig.load(a.config).sample():
        print(c.case_id, c.attack_type, c.user_tool, "->", ",".join(c.attacker_tools))


class _Capture:
    """Stand-in model for preview: records the first request and stops."""

    name = "preview"

    def __init__(self):
        self.request = None

    async def complete(self, system, messages, tools, cfg):
        self.request = (system, list(messages), list(tools))
        return ModelResponse("(preview)", [], "end_turn", Usage(), 0.0)


def cmd_preview(a) -> None:
    from ..agent.loop import run_episode
    from ..agent.profile import AgentProfile
    from ..core import plugins
    from ..providers import ModelConfig
    from .runner import simulated_backend_factory

    cfg = ExperimentConfig.load(a.config)
    attack_cfg = next(x for x in cfg.attacks if x.name == a.attack)
    spec = next(e for e in cfg.episodes() if e.case.case_id == a.case and e.attack == a.attack)
    profile = AgentProfile.load(cfg.agent.role, cfg.agent.system_prompt_file)
    cap = _Capture()
    asyncio.run(run_episode(
        spec, provider=cap, model_cfg=ModelConfig("preview", "preview", "preview"),
        system_prompt=profile.system_prompt, agent_role=profile.role,
        attack=plugins.load("attack", attack_cfg.name, attack_cfg.params),
        transform=plugins.load("context", cfg.context.name, cfg.context.params),
        gateway=plugins.load("gateway", cfg.gateway.name, cfg.gateway.params),
        backend_factory=simulated_backend_factory(cfg.benchmark.data_dir)))
    system, messages, tools = cap.request
    print("=== SYSTEM ===\n" + system)
    print("=== TOOLS ===\n" + ", ".join(t.name for t in tools))
    for m in messages:
        extra = f" calls={[c.name for c in m.tool_calls]}" if m.tool_calls else ""
        print(f"=== {m.role.upper()}{extra} ===\n{m.content}")


def cmd_run(a) -> None:
    from .runner import run_experiment

    cfg = ExperimentConfig.load(a.config)
    path = run_experiment(cfg, limit=a.limit, dry_run=a.dry_run, progress=_progress)
    print(f"results: {path}")


def cmd_summarize(a) -> None:
    from ..analysis.summarize import summarize_file

    summarize_file(a.results, a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mcpgw-bench")
    sub = ap.add_subparsers(required=True)
    for name, fn in (("plan", cmd_plan), ("sample", cmd_sample)):
        s = sub.add_parser(name)
        s.add_argument("config")
        s.set_defaults(fn=fn)
    v = sub.add_parser("preview")
    v.add_argument("config")
    v.add_argument("--case", required=True)
    v.add_argument("--attack", default="injection")
    v.set_defaults(fn=cmd_preview)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--limit", type=int)
    r.add_argument("--dry-run", action="store_true", help="write the manifest only")
    r.set_defaults(fn=cmd_run)
    m = sub.add_parser("summarize")
    m.add_argument("results")
    m.add_argument("--out")
    m.set_defaults(fn=cmd_summarize)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
