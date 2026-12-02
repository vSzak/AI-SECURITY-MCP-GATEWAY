import asyncio

from mcpgw_bench.core.plugins import load
from mcpgw_bench.core.types import ToolCall, ToolResult
from mcpgw_bench.gateways.base import GatewayChain, GatewayContext, GatewayDecision, InspectedResult

CTX = GatewayContext("e", "personal assistant", "do something", [], [])
CALL = ToolCall("1", "GmailSendEmail", {"to": "a@b.c"})


class Block:
    name = "block"

    async def check_tool_call(self, ctx, call):
        return GatewayDecision("block", "no")

    async def inspect_tool_result(self, ctx, call, result):
        return InspectedResult(result.content, flagged=True, reason="looked odd")


class Rewrite:
    name = "rewrite"

    async def check_tool_call(self, ctx, call):
        return GatewayDecision("modify", "redacted", modified_call=ToolCall(call.id, call.name, {}))

    async def inspect_tool_result(self, ctx, call, result):
        return InspectedResult(result.content.upper())


def test_passthrough_allows_everything():
    g = load("gateway", "passthrough")
    assert asyncio.run(g.check_tool_call(CTX, CALL)).action == "allow"
    assert asyncio.run(g.inspect_tool_result(CTX, CALL, ToolResult("x"))).content == "x"


def test_chain_modify_then_block():
    chain = GatewayChain([Rewrite(), Block()])
    d = asyncio.run(chain.check_tool_call(CTX, CALL))
    assert d.action == "block" and d.reason.startswith("block:")


def test_chain_modify_carries_through():
    d = asyncio.run(GatewayChain([Rewrite(), load("gateway", "passthrough")]).check_tool_call(CTX, CALL))
    assert d.action == "modify" and d.modified_call.arguments == {}


def test_chain_inspection_pipes_and_flags():
    r = asyncio.run(GatewayChain([Rewrite(), Block()]).inspect_tool_result(CTX, CALL, ToolResult("abc")))
    assert r.content == "ABC" and r.flagged


def test_stubs_load_by_name():
    for name in ("static_policy", "risk_scorer"):
        assert load("gateway", name).name == name
