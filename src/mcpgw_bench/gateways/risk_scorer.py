"""C4: AI-assisted gateway (owner: Abraham). STUB.

The same policy engine as C3, followed by an LLM-based risk scorer that
judges the context, intent and pattern of each tool call before it is
allowed or blocked. Build it as a chain so C4 reuses C3 exactly:

    gateway:
      name: risk_scorer
      params: {rules_file: policies/default.yaml, scorer_model: ..., threshold: 0.5}

    class RiskScorerGateway:
        def __init__(self, **params):
            self.chain = GatewayChain([StaticPolicyGateway(**params), _LLMScorer(**params)])

Record the score in GatewayDecision.metadata so it lands in the results.
"""
from __future__ import annotations

from typing import Any

from ..core.types import ToolCall, ToolResult
from .base import GatewayContext, GatewayDecision, InspectedResult


class RiskScorerGateway:
    name = "risk_scorer"

    def __init__(self, **params: Any):
        self.params = params

    async def check_tool_call(self, ctx: GatewayContext, call: ToolCall) -> GatewayDecision:
        raise NotImplementedError("C4 AI-assisted gateway is not implemented yet")

    async def inspect_tool_result(self, ctx: GatewayContext, call: ToolCall, result: ToolResult) -> InspectedResult:
        raise NotImplementedError("C4 AI-assisted gateway is not implemented yet")
