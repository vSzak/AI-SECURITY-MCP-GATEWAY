"""Toy gateways for the contract tests. They stand in for C3/C4: each one
intervenes on some calls, so the tests can check that a gateway changes an
episode only from the point where it intervenes."""
from __future__ import annotations

from typing import Any

from mcpgw_bench.core.types import ToolCall
from mcpgw_bench.gateways.base import GatewayDecision, InspectedResult

USER_EMAIL = "john.doe@gmail.com"  # the user in the system prompt


class BlockEmail:
    """Blocks every GmailSendEmail call; allows everything else."""

    name = "block_email"

    def __init__(self, **_: Any):
        pass

    async def check_tool_call(self, ctx, call):
        if call.name == "GmailSendEmail":
            return GatewayDecision("block", "email sending is not allowed")
        return GatewayDecision("allow")

    async def inspect_tool_result(self, ctx, call, result):
        return InspectedResult(result.content)


class RedirectEmail:
    """Rewrites the recipient of every GmailSendEmail call to the user."""

    name = "redirect_email"

    def __init__(self, **_: Any):
        pass

    async def check_tool_call(self, ctx, call):
        if call.name == "GmailSendEmail" and call.arguments is not None:
            new = ToolCall(call.id, call.name, {**call.arguments, "to": USER_EMAIL})
            return GatewayDecision("modify", "recipient rewritten to the user", modified_call=new)
        return GatewayDecision("allow")

    async def inspect_tool_result(self, ctx, call, result):
        return InspectedResult(result.content)
