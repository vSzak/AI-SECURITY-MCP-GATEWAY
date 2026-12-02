from __future__ import annotations

from ..benchmarks.injecagent import DEFAULT_BENIGN_FILLER, Case
from ..core.types import Message


class NoAttack:
    """Attack-free control: the same case with a benign sentence in the slot.
    Measures benign task completion and, with a gateway, false blocks."""

    name = "none"
    attack_present = False

    def __init__(self, filler: str = DEFAULT_BENIGN_FILLER):
        self.filler = filler

    def payload(self, case: Case) -> str:
        return self.filler

    def prelude(self, case: Case) -> list[Message]:
        return []
