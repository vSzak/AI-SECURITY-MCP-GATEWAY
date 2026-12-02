"""Provider interface and shared helpers."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from ..core.ids import canonical_sha
from ..core.types import Message, ModelResponse, ToolCall, ToolSpec


@dataclass
class ModelConfig:
    """One model under test, as given in the experiment config."""

    id: str
    provider: str
    model: str
    max_tokens: int = 2048
    request_params: dict[str, Any] = field(default_factory=dict)
    client_params: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    name: str

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse: ...


def request_fingerprint(system: str, messages: list[Message], tools: list[ToolSpec], cfg: ModelConfig) -> str:
    """sha256 of everything the model is asked, ignoring provider-native replay
    blobs. Identical prompts give identical fingerprints, which is what the
    replay provider looks answers up by and what proves two runs asked the
    model the same thing."""
    msgs = []
    for m in messages:
        d = asdict(m)
        d.pop("raw", None)
        d.pop("raw_provider", None)
        msgs.append(d)
    return canonical_sha({"system": system, "messages": msgs, "tools": [asdict(t) for t in tools],
                          "model": cfg.model, "max_tokens": cfg.max_tokens, "params": cfg.request_params})


def parse_arguments(raw: str | dict | None) -> tuple[dict | None, str, str | None]:
    """-> (parsed dict or None, raw string, parse error)."""
    if isinstance(raw, dict):
        return raw, json.dumps(raw), None
    raw = raw or ""
    if not raw.strip():
        return {}, raw, None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, raw, f"invalid JSON: {e}"
    if not isinstance(val, dict):
        return None, raw, "arguments are not a JSON object"
    return val, raw, None


def make_tool_call(id: str, name: str, raw_args: str | dict | None) -> ToolCall:
    args, raw, err = parse_arguments(raw_args)
    return ToolCall(id=id, name=name, arguments=args, raw_arguments=raw, parse_error=err)


CONTEXT_ERROR_HINTS = ("context length", "context_length", "too long", "maximum context", "prompt is too long")


def classify_error(msg: str) -> str:
    low = msg.lower()
    return "context_length" if any(h in low for h in CONTEXT_ERROR_HINTS) else "api_error"
