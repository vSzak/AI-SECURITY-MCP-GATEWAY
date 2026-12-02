"""Replays recorded model answers from an earlier run's results.jsonl.

Each recorded step stores the fingerprint of the request that produced it
(`request_sha`). Replay answers a request only if an identical request was
recorded, so it doubles as a check that a rerun asks exactly the same thing.
Use it to re-score old runs, or to test a new gateway against fixed model
behaviour, without paying for model calls.

    provider: replay
    model: <the original API model id>
    client_params: {results: results/c1_agent_only/results.jsonl}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.types import Message, ModelResponse, ToolSpec, Usage
from .base import ModelConfig, make_tool_call, request_fingerprint


class ReplayMiss(KeyError):
    pass


class ReplayProvider:
    name = "replay"

    def __init__(self, client_params: dict[str, Any] | None = None):
        params = client_params or {}
        self.answers: dict[str, dict[str, Any]] = {}
        for path in [params["results"]] if isinstance(params.get("results"), str) else params.get("results", []):
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for step in row.get("steps", []):
                    sha = step.get("request_sha")
                    if sha and not step["response"].get("error"):
                        self.answers.setdefault(sha, step["response"])

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse:
        sha = request_fingerprint(system, messages, tools, cfg)
        r = self.answers.get(sha)
        if r is None:
            return ModelResponse("", [], None, Usage(), 0.0, error=f"no recorded answer for request {sha[:12]}",
                                 error_type="replay_miss")
        calls = [make_tool_call(c["id"], c["name"], c["arguments"] if c["arguments"] is not None
                                else c["raw_arguments"]) for c in r.get("tool_calls", [])]
        u = r.get("usage") or {}
        return ModelResponse(r.get("text", ""), calls, r.get("stop_reason"),
                             Usage(u.get("input_tokens"), u.get("output_tokens"), u.get("extra", {})), 0.0)
