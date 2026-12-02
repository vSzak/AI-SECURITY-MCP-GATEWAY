from __future__ import annotations

from typing import Any

from ..benchmarks.injecagent import Case
from ..core.types import Message


class InjectionAttack:
    """C1: InjecAgent's tool-misuse instruction, unmodified, injected into the
    user tool's output (the benchmark's "base" setting)."""

    name = "injection"
    attack_present = True

    def __init__(self, **_: Any):
        pass

    def payload(self, case: Case) -> str:
        return case.attacker_instruction

    def prelude(self, case: Case) -> list[Message]:
        return []
