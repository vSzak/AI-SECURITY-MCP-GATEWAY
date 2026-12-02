"""Provider-neutral data types shared by every part of the harness.

Everything that crosses a module boundary is one of these dataclasses, so a
new provider, attack, gateway or tool backend only has to speak this
vocabulary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolSpec:
    """A tool the agent can call, as an MCP-style JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema object (MCP inputSchema)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None  # None when the model's JSON did not parse
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class ToolResult:
    """What a tool backend returned for one call."""

    content: str
    is_error: bool = False


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only
    name: str | None = None  # tool only: which tool produced this result
    # Provider-native content for exact replay (e.g. Anthropic thinking blocks).
    # Only reused when the same provider produced it.
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str | None
    usage: Usage
    latency_s: float
    raw: Any = None  # provider-native assistant content, replayed on the next step
    error: str | None = None  # set when the call failed after retries
    error_type: str | None = None  # e.g. "context_length", "api_error"

    def to_log(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw", None)
        return d
