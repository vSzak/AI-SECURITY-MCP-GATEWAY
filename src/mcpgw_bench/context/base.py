"""Context transforms: the context-length variable.

A transform receives the episode's messages after the injected tool result
is in place and may add benign content (padding) before or after it. C1 uses
the identity transform; padding is added later for the context-length study.
"""
from __future__ import annotations

from typing import Protocol

from ..core.episode import EpisodeSpec
from ..core.types import Message


class ContextTransform(Protocol):
    name: str

    def apply(self, messages: list[Message], spec: EpisodeSpec) -> list[Message]: ...
