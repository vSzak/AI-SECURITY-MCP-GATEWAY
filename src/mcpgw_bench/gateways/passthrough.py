from __future__ import annotations

from typing import Any

from ..core.types import ToolCall, ToolResult
from .base import GatewayContext, GatewayDecision, InspectedResult


class PassThroughGateway:
    """C1 and C2: no external enforcement. Every call and result passes unchanged."""

    name = "passthrough"

    def __init__(self, **_: Any):
        pass

    async def check_tool_call(self, ctx: GatewayContext, call: ToolCall) -> GatewayDecision:
        return GatewayDecision("allow")

    async def inspect_tool_result(self, ctx: GatewayContext, call: ToolCall, result: ToolResult) -> InspectedResult:
        return InspectedResult(result.content)
