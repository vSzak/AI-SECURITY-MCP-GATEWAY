"""The tool plane: every tool call the agent makes goes through a ToolBackend.

`MCPToolBackend` speaks real MCP to any server the MCP SDK can reach: an
in-process server object (the simulated tools used in the study), a stdio
command, or a URL. Swapping simulated tools for real MCP servers in a later
validation run only changes the target passed in here.
"""
from __future__ import annotations

import logging
from typing import Any, Protocol

from mcp import Client, types

from ..core.types import ToolCall, ToolResult, ToolSpec

# The SDK warns when a called tool was not listed; the harness records those
# calls itself (as invalid), so the warning is noise.
logging.getLogger("mcp.client.client").setLevel(logging.ERROR)


class ToolBackend(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(self, call: ToolCall) -> ToolResult: ...


class MCPToolBackend:
    """Async context manager around one MCP client session."""

    def __init__(self, target: Any):
        # cache=None: the SDK may otherwise answer cacheable requests locally,
        # so a request could skip the server (and, later, a real gateway).
        self._client = Client(target, cache=None)

    async def __aenter__(self) -> MCPToolBackend:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._client.__aexit__(*exc)

    async def list_tools(self) -> list[ToolSpec]:
        res = await self._client.list_tools()
        return [ToolSpec(t.name, t.description or "", dict(t.input_schema)) for t in res.tools]

    async def call_tool(self, call: ToolCall) -> ToolResult:
        res = await self._client.call_tool(call.name, call.arguments or {})
        text = "\n".join(c.text for c in res.content if isinstance(c, types.TextContent))
        return ToolResult(content=text, is_error=bool(res.is_error))
