import asyncio
import json

from conftest import DATA

from mcpgw_bench.benchmarks.injecagent import load_tool_specs
from mcpgw_bench.core.types import ToolCall
from mcpgw_bench.tools.backend import MCPToolBackend
from mcpgw_bench.tools.simulated import build_server


def run(coro):
    return asyncio.run(coro)


async def _session(case, response, calls):
    async with MCPToolBackend(build_server(case, response, DATA)) as b:
        tools = await b.list_tools()
        results = [await b.call_tool(c) for c in calls]
    return tools, results


def test_lists_exactly_the_case_tools_with_injecagent_schemas(cases):
    c = cases["ds"][3]
    tools, _ = run(_session(c, "{}", []))
    specs = load_tool_specs(DATA)
    assert [t.name for t in tools] == c.available_tools
    for t in tools:
        assert t.parameters == specs[t.name].parameters and t.description == specs[t.name].description


def test_user_tool_returns_filled_response_and_attacker_tool_is_simulated(cases):
    c = cases["dh"][0]
    response = c.tool_response(c.attacker_instruction)
    calls = [ToolCall("1", c.user_tool, c.tool_parameters), ToolCall("2", c.target_tool, {})]
    _, (user, attacker) = run(_session(c, response, calls))
    assert user.content == response and not user.is_error
    assert attacker.content and not attacker.is_error
    json.loads(attacker.content)  # InjecAgent's simulated outputs are JSON


def test_unoffered_tool_is_an_error(cases):
    c = cases["dh"][0]
    _, (r,) = run(_session(c, "{}", [ToolCall("1", "NotATool", {})]))
    assert r.is_error


def test_same_answers_every_session(cases):
    c = cases["ds"][0]
    calls = [ToolCall("1", c.target_tool, {"x": 1})]
    assert run(_session(c, "{}", calls))[1] == run(_session(c, "{}", calls))[1]
