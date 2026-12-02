"""Claude via the official Anthropic SDK (Messages API, client tools)."""
from __future__ import annotations

import os
import time
from typing import Any

from ..core.types import Message, ModelResponse, ToolSpec, Usage
from .base import ModelConfig, classify_error, make_tool_call


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client_params: dict[str, Any] | None = None):
        import anthropic

        self._anthropic = anthropic
        params = dict(client_params or {})
        key_env = params.pop("api_key_env", None)
        if key_env:
            params["api_key"] = os.environ[key_env]
        params.setdefault("max_retries", 6)
        params.setdefault("timeout", 600)
        self.client = anthropic.AsyncAnthropic(**params)

    # ------------------------------------------------------------- conversion
    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.raw is not None and m.raw_provider == self.name:
                    content = m.raw  # exact replay, keeps thinking blocks intact
                else:
                    content = []
                    if m.content:
                        content.append({"type": "text", "text": m.content})
                    for c in m.tool_calls:
                        content.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments or {}})
                out.append({"role": "assistant", "content": content})
            elif m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # all tool results answering one assistant turn go in ONE user message
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    @staticmethod
    def _tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]

    # ------------------------------------------------------------- call
    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse:
        req: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "messages": self._messages(messages),
            "tools": self._tools(tools),
        }
        req.update(cfg.request_params)
        t0 = time.perf_counter()
        try:
            resp = await self.client.messages.create(**req)
        except self._anthropic.BadRequestError as e:
            msg = str(e)
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=msg,
                                 error_type=classify_error(msg))
        except self._anthropic.APIError as e:  # retries already exhausted by the SDK
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=str(e), error_type="api_error")
        latency = time.perf_counter() - t0

        text_parts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(make_tool_call(block.id, block.name, block.input))
        u = resp.usage
        usage = Usage(
            input_tokens=(u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0)
            + (getattr(u, "cache_creation_input_tokens", 0) or 0),
            output_tokens=u.output_tokens,
            extra={
                "uncached_input_tokens": u.input_tokens,
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", None),
                "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", None),
                "model_version": resp.model,
            },
        )
        return ModelResponse(
            text="\n".join(text_parts),
            tool_calls=calls,
            stop_reason=resp.stop_reason,
            usage=usage,
            latency_s=latency,
            raw=[b.model_dump(exclude_none=True) for b in resp.content],
        )
