"""One episode = one case, under one attack, gateway, context transform,
model and repetition. A condition (C1-C4) is just a choice of these."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..benchmarks.injecagent import Case


@dataclass
class EpisodeSpec:
    episode_id: str  # stable hash of everything below, so runs can resume
    condition: str  # label from the config, e.g. "C1"
    model_id: str
    case: Case
    attack: str  # attack stage name, e.g. "injection" or "none" (attack-free control)
    gateway: str
    context: str
    context_params: dict[str, Any] = field(default_factory=dict)
    repetition: int = 0
    context_label: str = ""  # e.g. "identity" or "padding:unrelated:before:16000"

    def __post_init__(self):
        if not self.context_label:
            self.context_label = self.context
