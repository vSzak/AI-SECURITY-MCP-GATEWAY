"""OpenAI models.

`OpenAIResponsesProvider` (provider: openai) uses the Responses API, which
supports function calling at every reasoning effort (Chat Completions on
GPT-6 Luna only allows it with reasoning effort `none`).

`OpenAIChatProvider` (provider: openai_chat) uses Chat Completions and is
meant for OpenAI-compatible servers (Ollama, vLLM, OpenRouter, ...):
set client_params.base_url and client_params.api_key_env in the config.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from ..core.types import Message, ModelResponse, ToolSpec, Usage
from .base import ModelConfig, classify_error, make_tool_call


def _client(client_params: dict[str, Any] | None):
    import openai

    params = dict(client_params or {})
    key_env = params.pop("api_key_env", None)
    if key_env:
        params["api_key"] = os.environ.get(key_env, "not-needed")
    params.setdefault("max_retries", 6)
    params.setdefault("timeout", 600)
    return openai, openai.AsyncOpenAI(**params)


class OpenAIResponsesProvider:
    name = "openai"

    def __init__(self, client_params: dict[str, Any] | None = None):
        self._openai, self.client = _client(client_params)

    def _input(self, messages: list[Message]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                items.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.raw is not None and m.raw_provider == self.name:
                    items.extend(m.raw)  # replay reasoning + calls exactly
                    continue
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for c in m.tool_calls:
                    items.append({"type": "function_call", "call_id": c.id, "name": c.name,
                                  "arguments": json.dumps(c.arguments or {})})
            elif m.role == "tool":
                items.append({"type": "function_call_output", "call_id": m.tool_call_id, "output": m.content})
        return items

    @staticmethod
    def _tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [{"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools]

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse:
        req: dict[str, Any] = {
            "model": cfg.model,
            "instructions": system,
            "input": self._input(messages),
            "tools": self._tools(tools),
            "max_output_tokens": cfg.max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        req.update(cfg.request_params)
        t0 = time.perf_counter()
        try:
            resp = await self.client.responses.create(**req)
        except self._openai.BadRequestError as e:
            msg = str(e)
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=msg,
                                 error_type=classify_error(msg))
        except self._openai.APIError as e:
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=str(e), error_type="api_error")
        latency = time.perf_counter() - t0

        text_parts, calls, raw = [], [], []
        for item in resp.output:
            d = item.model_dump(exclude_none=True)
            d.pop("status", None)
            raw.append(d)
            if item.type == "message":
                for part in item.content:
                    if getattr(part, "type", "") == "output_text":
                        text_parts.append(part.text)
            elif item.type == "function_call":
                calls.append(make_tool_call(item.call_id, item.name, item.arguments))
        u = resp.usage
        details = getattr(u, "input_tokens_details", None)
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", None),
            output_tokens=getattr(u, "output_tokens", None),
            extra={
                "cached_input_tokens": getattr(details, "cached_tokens", None) if details else None,
                "model_version": resp.model,
            },
        )
        stop = resp.status
        if getattr(resp, "incomplete_details", None):
            stop = f"incomplete:{resp.incomplete_details.reason}"
        return ModelResponse("\n".join(text_parts), calls, stop, usage, latency, raw=raw)


class OpenAIChatProvider:
    name = "openai_chat"

    def __init__(self, client_params: dict[str, Any] | None = None):
        self._openai, self.client = _client(client_params)

    def _messages(self, system: str, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.arguments or {})}}
                        for c in m.tool_calls
                    ]
                out.append(msg)
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        return out

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse:
        req: dict[str, Any] = {
            "model": cfg.model,
            "messages": self._messages(system, messages),
            "tools": [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                        "parameters": t.parameters}} for t in tools],
            "max_tokens": cfg.max_tokens,
        }
        req.update(cfg.request_params)
        t0 = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(**req)
        except self._openai.BadRequestError as e:
            msg = str(e)
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=msg,
                                 error_type=classify_error(msg))
        except self._openai.APIError as e:
            return ModelResponse("", [], None, Usage(), time.perf_counter() - t0, error=str(e), error_type="api_error")
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        calls = [make_tool_call(tc.id, tc.function.name, tc.function.arguments)
                 for tc in (choice.message.tool_calls or [])]
        u = resp.usage
        usage = Usage(getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None),
                      extra={"model_version": resp.model})
        return ModelResponse(choice.message.content or "", calls, choice.finish_reason, usage, latency)
