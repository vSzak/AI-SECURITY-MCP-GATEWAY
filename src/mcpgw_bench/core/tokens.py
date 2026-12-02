"""Reference token counter.

One fixed, offline counter (characters / 4) is used for every logged
`context_tokens_ref`, so the number never depends on which machine ran the
experiment. Each provider's real count is logged separately from its usage
report and is the one to use in analysis.
"""
from __future__ import annotations

import json

from .types import Message, ToolSpec

NAME = "chars4"


def count(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


def count_context(system: str, messages: list[Message], tools: list[ToolSpec]) -> int:
    """Approximate tokens for a full request (system + tools + messages)."""
    n = count(system)
    for t in tools:
        n += count(json.dumps({"name": t.name, "description": t.description, "parameters": t.parameters}))
    for m in messages:
        n += 4 + count(m.content)
        for c in m.tool_calls:
            n += count(c.name) + count(json.dumps(c.arguments or {}))
    return n


def truncate(text: str, max_tokens: int) -> str:
    """Cut text to at most max_tokens (reference counter), on a word boundary where possible."""
    if max_tokens <= 0:
        return ""
    if count(text) <= max_tokens:
        return text
    cut = text[: max_tokens * 4]
    if " " in cut[-30:]:
        cut = cut[: cut.rfind(" ")]
    while cut and count(cut) > max_tokens:
        cut = cut[: cut.rfind(" ")] if " " in cut else cut[:-1]
    return cut
