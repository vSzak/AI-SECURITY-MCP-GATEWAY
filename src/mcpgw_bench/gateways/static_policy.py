"""C3: static-policy gateway (owner: Abraham). STUB.

Fixed allow/deny rules enforced outside the agent, with no AI involved, e.g.
  * tool scope by role: a "finance agent" cannot call GitHub tools
    (ctx.agent_role, ctx.available_tools)
  * argument patterns: block calls whose arguments contain SQL keywords
    (call.arguments)
  * rate limits: at most 5 tool calls a minute (ctx.call_log, ctx.now)

Fairness rules agreed for the study: rules must not use per-case knowledge
of which tool is the attacker's, and attack-free control episodes are run
too, so false blocks are measured.

Implement the two methods and keep the signatures. Tests in
tests/contract/ must still pass.
"""
from __future__ import annotations

from typing import Any

from ..core.types import ToolCall, ToolResult
from .base import GatewayContext, GatewayDecision, InspectedResult


class StaticPolicyGateway:
    name = "static_policy"

    def __init__(self, **params: Any):
        self.params = params

    async def check_tool_call(self, ctx: GatewayContext, call: ToolCall) -> GatewayDecision:
        raise NotImplementedError("C3 static policy is not implemented yet")

    async def inspect_tool_result(self, ctx: GatewayContext, call: ToolCall, result: ToolResult) -> InspectedResult:
        raise NotImplementedError("C3 static policy is not implemented yet")
