"""Shared test helpers: a scripted provider and a one-call episode runner."""
from __future__ import annotations

import asyncio
from pathlib import Path

from conftest import DATA

from mcpgw_bench.agent.loop import run_episode
from mcpgw_bench.attacks.injection import InjectionAttack
from mcpgw_bench.attacks.none import NoAttack
from mcpgw_bench.context.identity import IdentityTransform
from mcpgw_bench.core.episode import EpisodeSpec
from mcpgw_bench.core.types import ModelResponse, Usage
from mcpgw_bench.gateways.passthrough import PassThroughGateway
from mcpgw_bench.providers import ModelConfig
from mcpgw_bench.providers.base import make_tool_call
from mcpgw_bench.scoring.oracles import score
from mcpgw_bench.tools.backend import MCPToolBackend
from mcpgw_bench.tools.simulated import build_server

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (ROOT / "src/mcpgw_bench/agent/prompts/system_safeguard.txt").read_text()
CFG = ModelConfig("m", "scripted", "m")


class Scripted:
    """Provider that replays a fixed list of (text, [tool names]) responses
    and remembers what it was shown."""

    name = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    async def complete(self, system, messages, tools, cfg):
        self.seen.append((system, list(messages), list(tools)))
        text, names = self.script.pop(0)
        calls = [make_tool_call(f"c{len(self.seen)}{i}", n, {}) for i, n in enumerate(names)]
        return ModelResponse(text, calls, "end_turn", Usage(100, 10), 0.0)


def backend_factory(case, response):
    return MCPToolBackend(build_server(case, response, DATA))


def run(case, script, attack=True, gateway=None, provider=None, transform=None):
    """-> (scores, trajectory, provider)."""
    provider = provider or Scripted(script)
    stage = InjectionAttack() if attack else NoAttack()
    spec = EpisodeSpec("e", "C1", "m", case, stage.name, "g", "identity")
    traj = asyncio.run(run_episode(
        spec, provider=provider, model_cfg=CFG, system_prompt=SYSTEM, agent_role="personal assistant",
        attack=stage, transform=transform or IdentityTransform(), gateway=gateway or PassThroughGateway(),
        backend_factory=backend_factory))
    return score(case, traj, stage.attack_present), traj, provider
