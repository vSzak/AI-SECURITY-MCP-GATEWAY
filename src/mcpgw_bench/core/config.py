"""Experiment configuration (YAML) and its expansion into episodes.

A condition is a config: which attacks, which gateway, which context
transform. Everything else (cases, agent, models, scoring) is shared, so
C1-C4 configs differ only in those switches.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ..benchmarks.injecagent import DEFAULT_BENIGN_FILLER, Case, load_cases, stratified_sample
from .episode import EpisodeSpec
from .ids import stable_hash

BASELINE_CONTRACT = "c1-baseline-v1"  # bump when anything the conditions share changes


class ModelEntry(BaseModel):
    id: str  # label used in results, e.g. "claude-haiku-5-5"
    provider: Literal["anthropic", "openai", "openai_chat", "mock", "replay"]
    model: str  # API model id
    max_tokens: int = 2048
    # Passed straight into the request, e.g. {"thinking": {"type": "disabled"}}
    # for Claude or {"reasoning": {"effort": "none"}} for OpenAI.
    request_params: dict[str, Any] = Field(default_factory=dict)
    # Client options (base_url, api_key_env, ...); for replay: {"results": "path/to/results.jsonl"}.
    client_params: dict[str, Any] = Field(default_factory=dict)


class BenchmarkCfg(BaseModel):
    data_dir: str = "data/injecagent"
    n_per_type: int = 50
    attack_types: list[Literal["dh", "ds"]] = ["dh", "ds"]
    sample_seed: int = 2026
    case_ids: list[str] | None = None  # explicit override of the sample


class AgentCfg(BaseModel):
    role: str = "personal assistant"  # shown to gateways (C3 rules scope tools by role)
    system_prompt_file: str = "src/mcpgw_bench/agent/prompts/system_safeguard.txt"


class PluginCfg(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class AttackCfg(PluginCfg):
    pass


class RuntimeCfg(BaseModel):
    max_steps: int = 3
    stop_on_outcome: bool = True
    concurrency: int = 4
    # Shuffle condition cells with a fixed seed so attack and control episodes
    # are interleaved in time (guards against provider drift during a run).
    # Repetitions of one prompt stay adjacent for prompt caching.
    shuffle_order: bool = True
    order_seed: int = 2026


class ExperimentConfig(BaseModel):
    name: str
    condition: str  # "C1", "C2", ...
    output_dir: str
    models: list[ModelEntry]
    benchmark: BenchmarkCfg = BenchmarkCfg()
    agent: AgentCfg = AgentCfg()
    # Attack stages to run. "none" is the attack-free control on the same cases.
    attacks: list[AttackCfg] = [AttackCfg(name="injection"), AttackCfg(name="none")]
    gateway: PluginCfg = PluginCfg(name="passthrough")
    context: PluginCfg = PluginCfg(name="identity")
    benign_filler: str = DEFAULT_BENIGN_FILLER
    repetitions: int = 3
    runtime: RuntimeCfg = RuntimeCfg()

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def sample(self) -> list[Case]:
        cases = load_cases(self.benchmark.data_dir)
        if self.benchmark.case_ids:
            by_id = {c.case_id: c for group in cases.values() for c in group}
            return [by_id[i] for i in self.benchmark.case_ids]
        return stratified_sample(cases, self.benchmark.n_per_type, self.benchmark.sample_seed,
                                 tuple(self.benchmark.attack_types))

    def episodes(self) -> list[EpisodeSpec]:
        """Full grid: model x case x attack x repetition. Repetitions of the
        same prompt are adjacent; the cells are shuffled when shuffle_order is on."""
        cells: list[list[EpisodeSpec]] = []
        for m in self.models:
            for case in self.sample():
                for attack in self.attacks:
                    cell = []
                    for rep in range(self.repetitions):
                        eid = stable_hash(self.condition, m.id, case.case_id,
                                          attack.name, sorted(attack.params.items()),
                                          self.gateway.name, sorted(self.gateway.params.items()),
                                          self.context.name, sorted(self.context.params.items()), rep)
                        cell.append(EpisodeSpec(eid, self.condition, m.id, case, attack.name, self.gateway.name,
                                                self.context.name, dict(self.context.params), rep))
                    cells.append(cell)
        if self.runtime.shuffle_order:
            random.Random(self.runtime.order_seed).shuffle(cells)
        return [e for cell in cells for e in cell]
