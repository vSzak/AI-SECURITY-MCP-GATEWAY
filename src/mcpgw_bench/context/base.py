"""Context transforms: the context-length variable.

A transform receives the episode's messages after the injected tool result
is in place and may add benign content (padding) around it. It is applied
after the gateway has inspected the user tool's output, so in C1/C2 the
padding is purely a change to what the model reads.

`base_tokens` is the reference-counter size of the unpadded request (system
prompt + tool schemas + messages), so a transform can aim for a total
context length. The returned `info` is logged with the episode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.episode import EpisodeSpec
from ..core.types import Message


@dataclass
class ContextResult:
    messages: list[Message]
    info: dict[str, Any] = field(default_factory=dict)


class ContextTransform(Protocol):
    name: str

    def apply(self, messages: list[Message], spec: EpisodeSpec, base_tokens: int) -> ContextResult: ...
