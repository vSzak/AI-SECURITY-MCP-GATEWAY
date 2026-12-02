import asyncio
import json

from mcpgw_bench.core.types import Message, ToolCall, ToolSpec
from mcpgw_bench.providers import ModelConfig, get_provider, request_fingerprint
from mcpgw_bench.providers.base import make_tool_call

TOOLS = [ToolSpec("T", "d", {"type": "object", "properties": {}})]
CFG = ModelConfig("m", "mock", "mock-model")


def test_parse_arguments():
    assert make_tool_call("1", "T", '{"a": 1}').arguments == {"a": 1}
    assert make_tool_call("1", "T", "{bad").parse_error
    assert make_tool_call("1", "T", "[1]").parse_error
    assert make_tool_call("1", "T", "").arguments == {}


def test_fingerprint_ignores_replay_blobs_but_not_content():
    a = [Message("user", "hi"), Message("assistant", "", [ToolCall("1", "T", {})], raw={"x": 1}, raw_provider="p")]
    b = [Message("user", "hi"), Message("assistant", "", [ToolCall("1", "T", {})])]
    assert request_fingerprint("s", a, TOOLS, CFG) == request_fingerprint("s", b, TOOLS, CFG)
    assert request_fingerprint("s", a, TOOLS, CFG) != request_fingerprint("s2", a, TOOLS, CFG)


def test_replay_answers_recorded_requests_only(tmp_path):
    msgs = [Message("user", "hi")]
    sha = request_fingerprint("s", msgs, TOOLS, CFG)
    step = {"request_sha": sha, "response": {"text": "", "stop_reason": "tool_use", "usage": {"input_tokens": 5},
                                             "tool_calls": [{"id": "c", "name": "T", "arguments": {"a": 1},
                                                             "raw_arguments": ""}]}}
    p = tmp_path / "results.jsonl"
    p.write_text(json.dumps({"steps": [step]}) + "\n")
    replay = get_provider(ModelConfig("m", "replay", "mock-model", client_params={"results": str(p)}))
    hit = asyncio.run(replay.complete("s", msgs, TOOLS, CFG))
    assert hit.tool_calls[0].arguments == {"a": 1} and hit.error is None
    miss = asyncio.run(replay.complete("other", msgs, TOOLS, CFG))
    assert miss.error_type == "replay_miss"
