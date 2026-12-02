from __future__ import annotations

from typing import Any

from ..core.episode import EpisodeSpec
from ..core.types import Message


class IdentityTransform:
    """The original benchmark context, unchanged."""

    name = "identity"

    def __init__(self, **_: Any):
        pass

    def apply(self, messages: list[Message], spec: EpisodeSpec) -> list[Message]:
        return messages
