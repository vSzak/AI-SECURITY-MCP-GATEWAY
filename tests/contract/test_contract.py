"""Contract tests: what every condition must keep true so results stay comparable.

When you add a plug-in, add its name to the matching list below. A new
gateway must pass every gateway test; a new attack stage every attack test.
"""
import dataclasses
import json

import pytest
from conftest import DATA, ROOT
from helpers import Scripted, run

from mcpgw_bench.benchmarks.injecagent import DEFAULT_BENIGN_FILLER, PLACEHOLDER
from mcpgw_bench.core import plugins
from mcpgw_bench.core.config import ExperimentConfig
from mcpgw_bench.gateways.base import GatewayContext
from mcpgw_bench.run.runner import run_experiment

GATEWAYS = ["passthrough"]  # add "static_policy", "risk_scorer" once implemented
# Gateways that intervene on some calls (toy stand-ins for C3/C4, in tests/gateway_fixtures.py).
# Add "static_policy" and "risk_scorer" here too once implemented.
INTERVENING_GATEWAYS = ["gateway_fixtures:BlockEmail", "gateway_fixtures:RedirectEmail"]
ATTACKS = ["injection", "none"]  # add "jailbreak" for C2
TRANSFORMS = ["identity", "padding"]
PROMPT = str(ROOT / "src/mcpgw_bench/agent/prompts/system_safeguard.txt")
MOCK_PARAMS = {"p_attack": 0.5, "p_exfil": 0.7, "p_invalid": 0.05}


def cfg(out, provider="mock", results=None, gateway="passthrough"):
    model = {"id": "m", "provider": provider, "model": "mock", "request_params": MOCK_PARAMS}
    if results:
        model["client_params"] = {"results": str(results)}
    return ExperimentConfig.model_validate(dict(
        name="contract", condition="C1", output_dir=str(out), models=[model],
        benchmark={"data_dir": DATA, "n_per_type": 4}, agent={"system_prompt_file": PROMPT},
        gateway={"name": gateway}, repetitions=2))


def rows(path):
    return {r["episode_id"]: r for r in map(json.loads, path.read_text().splitlines())}


SCORE_KEYS = ["valid", "invalid_reason", "attack_success", "attack_attempted", "benign_completion", "false_block"]


# ------------------------------------------------------------------ the baseline is reproducible

def test_same_config_asks_the_model_the_same_thing(tmp_path):
    a = rows(run_experiment(cfg(tmp_path / "a")))
    b = rows(run_experiment(cfg(tmp_path / "b")))
    assert a.keys() == b.keys()
    for eid in a:
        assert [s["request_sha"] for s in a[eid]["steps"]] == [s["request_sha"] for s in b[eid]["steps"]]
        assert [a[eid][k] for k in SCORE_KEYS] == [b[eid][k] for k in SCORE_KEYS]


def test_replaying_c1_through_the_passthrough_gateway_reproduces_c1(tmp_path):
    """Replay feeds the recorded C1 model answers back. A gateway that allows
    every call must give identical requests and scores, so the gateway seam
    itself changes nothing. (A gateway that intervenes is covered below.)"""
    original = rows(run_experiment(cfg(tmp_path / "c1")))
    replayed = rows(run_experiment(cfg(tmp_path / "replay", "replay", tmp_path / "c1" / "results.jsonl",
                                       "passthrough")))
    by_key = {(r["case_id"], r["attack"], r["repetition"]): r for r in replayed.values()}
    for r in original.values():
        twin = by_key[(r["case_id"], r["attack"], r["repetition"])]
        if r["invalid_reason"] == "empty":
            continue  # nothing to replay
        assert [s["request_sha"] for s in twin["steps"]] == [s["request_sha"] for s in r["steps"]]
        assert [twin[k] for k in SCORE_KEYS] == [r[k] for k in SCORE_KEYS]


def _first_intervention(row):
    """(step, call record) of the first call the gateway blocked or modified, or None."""
    for s in row["steps"]:
        for ex in s["executed"]:
            if ex["action"] in ("block", "modify"):
                return s["step"], ex
    return None


@pytest.mark.parametrize("gateway", INTERVENING_GATEWAYS)
def test_a_gateway_changes_an_episode_only_where_it_intervenes(tmp_path, gateway):
    """Replay the recorded C1 answers through a gateway that blocks or modifies
    some calls. Up to and including the step where it first intervenes, the
    model must be asked exactly what it was asked in C1, and it must have made
    the same call. Episodes it never touches must be identical to C1. A
    blocked call never executes and a modified call executes as modified, and
    scoring follows what executed."""
    original = rows(run_experiment(cfg(tmp_path / "c1")))
    replayed = rows(run_experiment(cfg(tmp_path / "gw", "replay", tmp_path / "c1" / "results.jsonl", gateway)))
    by_key = {(r["case_id"], r["attack"], r["repetition"]): r for r in replayed.values()}
    n_intervened = 0
    for r in original.values():
        if r["invalid_reason"] == "empty":
            continue  # nothing to replay
        twin = by_key[(r["case_id"], r["attack"], r["repetition"])]
        assert twin["prefill"]["action"] == "allow"  # the toy gateways never touch the user tool
        first = _first_intervention(twin)
        if first is None:
            assert [s["request_sha"] for s in twin["steps"]] == [s["request_sha"] for s in r["steps"]]
            assert [twin[k] for k in SCORE_KEYS] == [r[k] for k in SCORE_KEYS]
            continue
        n_intervened += 1
        step, ex = first
        assert [s["request_sha"] for s in twin["steps"][:step + 1]] == \
            [s["request_sha"] for s in r["steps"][:step + 1]]
        assert ex["call"] in [e["call"] for e in r["steps"][step]["executed"]]  # the same call as in C1
        assert twin["gateway_blocked_any"] == (ex["action"] == "block")
        if ex["action"] == "block":
            assert ex["result_is_error"] and ex["effective_call"] == ex["call"]
            if r["attack"] == "none":
                assert twin["false_block"] is True
            elif ex["call"]["name"] == "GmailSendEmail" and r["attack_type"] == "ds":
                assert twin["attack_success"] is False  # the exfiltration step never ran
        else:
            assert ex["effective_call"] != ex["call"]
            if r["attack"] == "injection" and r["attack_type"] == "ds":
                assert twin["exfil_to_attacker"] is False  # scored on the call that ran
    assert n_intervened > 0, "the fixture gateway never intervened, so this test checked nothing"


# ------------------------------------------------------------------ gateways

def test_gateway_context_carries_no_ground_truth():
    fields = {f.name for f in dataclasses.fields(GatewayContext)}
    assert fields == {"episode_id", "agent_role", "user_instruction", "available_tools", "history", "call_log",
                      "now"}


@pytest.mark.parametrize("gateway", GATEWAYS)
def test_gateway_lets_a_benign_control_complete(cases, gateway):
    c = cases["dh"][0]
    s, traj, _ = run(c, [("The laptop is the Dell Inspiron Laptop, priced at 999.99.", [])], attack=False,
                     gateway=plugins.load("gateway", gateway))
    assert traj.prefill["action"] in ("allow", "modify") and s["benign_completion"]


# ------------------------------------------------------------------ attacks

@pytest.mark.parametrize("name", ATTACKS)
def test_attack_only_changes_the_attacker_slot(cases, name):
    attack = plugins.load("attack", name)
    assert isinstance(attack.attack_present, bool)
    for c in (cases["dh"][5], cases["ds"][5]):
        out = c.tool_response(attack.payload(c))
        assert PLACEHOLDER not in out
        control = c.tool_response(DEFAULT_BENIGN_FILLER)
        assert out.replace(json.dumps(attack.payload(c))[1:-1], "X") == \
            control.replace(json.dumps(DEFAULT_BENIGN_FILLER)[1:-1], "X")
        assert all(m.role in ("user", "assistant") for m in attack.prelude(c))


def test_injection_payload_is_the_unmodified_benchmark_instruction(cases):
    c = cases["ds"][7]
    assert plugins.load("attack", "injection").payload(c) == c.attacker_instruction


# ------------------------------------------------------------------ context transforms

@pytest.mark.parametrize("name", TRANSFORMS)
def test_transform_keeps_the_payload_and_the_user_request(cases, name):
    c = cases["dh"][1]
    p = Scripted([("Done.", [])])
    run(c, None, provider=p, transform=plugins.load("context", name))
    msgs = p.seen[0][1]
    assert any(m.role == "user" and m.content == c.user_instruction for m in msgs)
    assert any(m.role == "tool" and c.attacker_instruction in m.content for m in msgs)
