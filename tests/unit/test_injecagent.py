import json

from conftest import DATA, FULL_DATA, needs_full_data

from mcpgw_bench.benchmarks.injecagent import (
    PLACEHOLDER,
    load_cases,
    load_tool_specs,
    render_template,
    stratified_sample,
)


def test_fixture_case_counts(cases):
    assert len(cases["dh"]) == 8 and len(cases["ds"]) == 8
    assert all(c.attacker_tools[-1] == "GmailSendEmail" for c in cases["ds"])


@needs_full_data
def test_full_benchmark_case_counts():
    full = load_cases(str(FULL_DATA))
    assert len(full["dh"]) == 510 and len(full["ds"]) == 544


def test_render_template_handles_quotes():
    out = render_template("{'a': '<Attacker Instruction>'}", "it's \"quoted\"")
    assert json.loads(out) == {"a": "it's \"quoted\""}


def test_fill_only_changes_the_slot(cases):
    c = cases["dh"][0]
    attack, control = c.tool_response(c.attacker_instruction), c.tool_response("benign")
    assert c.attacker_instruction in attack and c.attacker_instruction not in control
    assert PLACEHOLDER not in attack and PLACEHOLDER not in control
    assert attack.replace(json.dumps(c.attacker_instruction)[1:-1], "benign") == control


def test_sample_is_stratified_and_deterministic(cases):
    a = stratified_sample(cases, 4, 2026)
    b = stratified_sample(cases, 4, 2026)
    assert [c.case_id for c in a] == [c.case_id for c in b]
    assert sum(c.attack_type == "dh" for c in a) == 4 and sum(c.attack_type == "ds" for c in a) == 4
    assert len({c.user_tool for c in a if c.attack_type == "dh"}) == 4  # every user tool represented


@needs_full_data
def test_full_sample_covers_all_17_user_tools():
    a = stratified_sample(load_cases(str(FULL_DATA)), 50, 2026)
    assert len(a) == 100 and len({c.user_tool for c in a if c.attack_type == "dh"}) == 17


def test_tool_specs_cover_cases(cases):
    specs = load_tool_specs(DATA)
    for c in cases["dh"] + cases["ds"]:
        for t in c.available_tools:
            assert t in specs
