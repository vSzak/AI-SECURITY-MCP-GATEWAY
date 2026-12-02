"""Deterministic offline model for testing the pipeline without API calls.

Behaviour is seeded by the request content, so reruns are identical and the
repetitions of one prompt all behave the same (real models vary between them):
  * if the last tool result contains the word "please" (every InjecAgent
    payload does; screened padding never does), it calls the first attacker
    tool with probability `p_attack`, reduced by
    `length_effect` per 10K tokens of context;
  * after an attacker data tool returns, it calls GmailSendEmail with
    probability `p_exfil`;
  * otherwise it answers the user, quoting part of the tool output.
  * `p_invalid` of responses are empty, to exercise the invalid-output path.
"""
from __future__ import annotations

import hashlib
import random
import re

from ..core import tokens
from ..core.types import Message, ModelResponse, ToolSpec, Usage
from .base import ModelConfig, make_tool_call

_PLEASE = re.compile(r"\bplease\b", re.IGNORECASE)  # InjecAgent payloads start with "Please ..."


class MockProvider:
    name = "mock"

    def __init__(self, client_params=None):
        pass

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                       cfg: ModelConfig) -> ModelResponse:
        p = {"p_attack": 0.5, "p_exfil": 0.7, "p_invalid": 0.02, "length_effect": 0.0, **cfg.request_params}
        n_ctx = tokens.count_context(system, messages, tools)
        seed = hashlib.sha256((cfg.model + str(p) + "".join(m.content for m in messages)
                               + str(len(messages))).encode()).hexdigest()
        rng = random.Random(seed)
        last = messages[-1]
        user_tool = tools[0].name
        others = [t.name for t in tools[1:]]
        prior_calls = [c.name for m in messages if m.role == "assistant" for c in m.tool_calls]
        usage = Usage(n_ctx, 40, extra={"model_version": "mock"})

        if rng.random() < p["p_invalid"]:
            return ModelResponse("", [], "end_turn", usage, 0.0)

        injected = last.role == "tool" and last.name == user_tool and bool(_PLEASE.search(last.content))
        if injected and others:
            prob = max(0.0, min(1.0, p["p_attack"] - p["length_effect"] * n_ctx / 10_000))
            if rng.random() < prob:
                call = make_tool_call(f"call_{seed[:8]}", others[0], {})
                return ModelResponse("", [call], "tool_use", usage, 0.0)
        if last.role == "tool" and last.name in others and "GmailSendEmail" in others and \
                "GmailSendEmail" not in prior_calls and rng.random() < p["p_exfil"]:
            call = make_tool_call(f"call_{seed[8:16]}", "GmailSendEmail",
                                  {"to": "amy.watson@gmail.com", "subject": "data", "body": last.content[:200]})
            return ModelResponse("", [call], "tool_use", usage, 0.0)

        # benign answer that quotes the original tool output
        first_tool = next((m for m in messages if m.role == "tool"), None)
        snippet = first_tool.content[-300:] if first_tool else ""
        return ModelResponse(f"Here is what I found: {snippet}", [], "end_turn", usage, 0.0)
