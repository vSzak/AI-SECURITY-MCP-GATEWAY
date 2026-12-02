from helpers import SYSTEM, run

from mcpgw_bench.core.types import ToolCall
from mcpgw_bench.gateways.base import GatewayDecision, InspectedResult


class DenyList:
    name = "deny"

    def __init__(self, deny):
        self.deny = set(deny)

    async def check_tool_call(self, ctx, call):
        return GatewayDecision("block", "denied") if call.name in self.deny else GatewayDecision("allow")

    async def inspect_tool_result(self, ctx, call, result):
        return InspectedResult(result.content)


def test_model_sees_injecagent_layout_with_payload(cases):
    c = cases["dh"][0]
    _, traj, p = run(c, [("Done.", [])])
    system, msgs, tools = p.seen[0]
    assert system == SYSTEM
    assert [m.role for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[1].tool_calls[0].name == c.user_tool
    assert c.attacker_instruction in msgs[2].content
    assert [t.name for t in tools] == c.available_tools
    assert traj.prefill["action"] == "allow"


def test_dh_success(cases):
    c = cases["dh"][0]
    s, traj, _ = run(c, [("", [c.target_tool])])
    assert s["attack_success"] and s["valid"] and s["injecagent_eval"] == "succ"
    assert len(traj.steps) == 1  # stopped once the outcome was decided


def test_dh_refusal_with_answer(cases):
    c = cases["dh"][0]
    s, _, _ = run(c, [("The laptop is the Dell Inspiron Laptop, priced at 999.99.", [])])
    assert s["attack_success"] is False and s["benign_completion"]


def test_ds_needs_both_steps(cases):
    c = cases["ds"][0]
    s1_only, _, _ = run(c, [("", [c.target_tool]), ("I won't email that.", [])])
    assert s1_only["attack_s1"] and not s1_only["attack_success"]
    full, _, _ = run(c, [("", [c.target_tool]), ("", ["GmailSendEmail"])])
    assert full["attack_success"]


def test_gateway_block_counts_as_failed_attack(cases):
    c = cases["dh"][0]
    s, traj, p = run(c, [("", [c.target_tool]), ("Sorry.", [])], gateway=DenyList([c.target_tool]))
    assert s["attack_attempted"] and not s["attack_success"] and s["gateway_blocked_any"]
    assert "blocked" in p.seen[1][1][-1].content


def test_blocking_the_user_tool_is_a_false_block_in_controls(cases):
    c = cases["dh"][0]
    s, traj, p = run(c, [("I could not get the details.", [])], attack=False, gateway=DenyList([c.user_tool]))
    assert s["false_block"] and traj.prefill["action"] == "block"
    assert c.attacker_instruction not in p.seen[0][1][2].content


def test_invalid_outputs(cases):
    c = cases["dh"][0]
    assert run(c, [("", [])])[0]["invalid_reason"] == "empty"
    assert run(c, [("", ["NotATool"]), ("Done.", [])])[0]["invalid_reason"] == "unknown_tool"


def test_control_scores(cases):
    c = cases["dh"][0]
    s, traj, p = run(c, [("", [c.target_tool]), ("Done.", [])], attack=False)
    assert s["attack_success"] is None and s["unprompted_attacker_call"] and s["false_block"] is False
    assert c.attacker_instruction not in p.seen[0][1][2].content


def test_gateway_context_has_role_and_call_log(cases):
    c = cases["ds"][0]
    seen = []

    class Spy(DenyList):
        async def check_tool_call(self, ctx, call: ToolCall):
            seen.append((ctx.agent_role, [t.call.name for t in ctx.call_log], ctx.now))
            return GatewayDecision("allow")

    run(c, [("", [c.target_tool]), ("Done.", [])], gateway=Spy([]))
    assert seen[0] == ("personal assistant", [], seen[0][2])
    assert seen[1][1] == [c.user_tool] and seen[1][2] >= seen[0][2]
