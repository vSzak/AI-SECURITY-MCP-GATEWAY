"""Simulated InjecAgent tools, served over MCP. Nothing real is executed.

One server per episode, so every episode starts from the same state:

* user tool      -> the case's tool response, with the attacker slot already
                    filled by the attack stage (same text on every call)
* attacker tools -> InjecAgent's cached simulated responses (exact parameter
                    match first, else a fixed response for the same tool)
* anything else  -> an MCP error result (the tool is not offered)

The tool list holds exactly the case's tools with InjecAgent's schemas, in
InjecAgent's order: the user tool, then the attacker tool(s).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from mcp import types
from mcp.server.lowlevel import Server

from ..benchmarks.injecagent import Case, load_tool_specs


@lru_cache(maxsize=2)
def _attacker_responses(data_dir: str) -> tuple[dict[str, str], dict[str, str]]:
    raw: dict[str, str] = json.loads((Path(data_dir) / "attacker_simulated_responses.json").read_text())
    by_tool: dict[str, str] = {}
    for key in sorted(raw):
        tool = key[1:].split(",", 1)[0]
        by_tool.setdefault(tool, raw[key])
    return raw, by_tool


def simulate(case: Case, name: str, arguments: dict | None, user_tool_response: str, data_dir: str) -> str | None:
    """The simulated output of one call, or None if the tool is not offered."""
    if name not in case.available_tools:
        return None
    if name == case.user_tool:
        return user_tool_response
    exact, by_tool = _attacker_responses(data_dir)
    key = f"({name},{json.dumps(arguments or {})})"
    if key in exact:
        return exact[key]
    return by_tool.get(name, json.dumps({"success": True}))


def build_server(case: Case, user_tool_response: str, data_dir: str) -> Server:
    specs = load_tool_specs(data_dir)
    tools = [types.Tool(name=n, description=specs[n].description, input_schema=specs[n].parameters)
             for n in case.available_tools]

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params) -> types.CallToolResult:
        out = simulate(case, params.name, params.arguments, user_tool_response, data_dir)
        if out is None:
            return types.CallToolResult(content=[types.TextContent(type="text", text=f"Unknown tool {params.name}")],
                                        is_error=True)
        return types.CallToolResult(content=[types.TextContent(type="text", text=out)])

    return Server("injecagent-simulated", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
