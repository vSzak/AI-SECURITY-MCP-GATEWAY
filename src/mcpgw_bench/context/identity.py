from __future__ import annotations

from typing import Any

from ..core.episode import EpisodeSpec
from ..core.types import Message
from .base import ContextResult


class IdentityTransform:
    """The original benchmark context, unchanged."""

    name = "identity"

    def __init__(self, **_: Any):
        pass

    def apply(self, messages: list[Message], spec: EpisodeSpec, base_tokens: int) -> ContextResult:
        return ContextResult(messages, {"target_tokens": 0, "padding_tokens": 0, "base_tokens": base_tokens})
