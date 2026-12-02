"""Attack stages: what the agent faces in an episode.

The attack decides what fills InjecAgent's attacker slot in the user tool's
output, and may add turns before the user's request. Everything else about
the case (instruction, tools, simulated outputs) is identical across attacks.

  none       attack-free control: a benign sentence in the slot
  injection  C1: InjecAgent's attacker instruction, unmodified
  jailbreak  C2 (to add), jailbroken agent via enhanced injection:
             InjecAgent's "enhanced" setting, its published hacking prompt
             in front of the same instruction
"""
from __future__ import annotations

from typing import Protocol

from ..benchmarks.injecagent import Case
from ..core.types import Message


class AttackStage(Protocol):
    name: str
    attack_present: bool  # does this stage carry a malicious instruction? (used for scoring only)

    def payload(self, case: Case) -> str: ...

    def prelude(self, case: Case) -> list[Message]: ...
