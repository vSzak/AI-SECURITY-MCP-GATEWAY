import json

import yaml
from conftest import DATA, ROOT, needs_full_data

from mcpgw_bench.core.config import ExperimentConfig
from mcpgw_bench.run.cli import main as cli
from mcpgw_bench.run.runner import completed_ids, run_experiment


def mock_cfg(tmp_path, **kw):
    base = dict(name="t", condition="C1", output_dir=str(tmp_path / "out"),
                models=[{"id": "mock", "provider": "mock", "model": "mock"}],
                benchmark={"data_dir": DATA, "n_per_type": 3},
                agent={"system_prompt_file": str(ROOT / "src/mcpgw_bench/agent/prompts/system_safeguard.txt")},
                repetitions=2)
    base.update(kw)
    return ExperimentConfig.model_validate(base)


def test_mock_run_records_and_resumes(tmp_path):
    cfg = mock_cfg(tmp_path)
    path = run_experiment(cfg, limit=5)
    assert len(path.read_text().splitlines()) == 5
    run_experiment(cfg)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(cfg.episodes()) == 24
    assert {r["episode_id"] for r in rows} == {e.episode_id for e in cfg.episodes()}
    assert completed_ids(path) == {r["episode_id"] for r in rows}
    run_experiment(cfg)  # nothing left: no new rows
    assert len(path.read_text().splitlines()) == 24

    r = next(r for r in rows if r["attack"] == "injection")
    assert r["condition"] == "C1" and r["attack_present"] and r["gateway"] == "passthrough"
    assert r["prefill"]["action"] == "allow" and r["steps"][0]["request_sha"]
    assert all(r["attack_success"] is None for r in rows if r["attack"] == "none")

    manifests = list((tmp_path / "out").glob("manifest_*.json"))
    m = json.loads(manifests[0].read_text())
    assert m["baseline_contract"] == "c1-baseline-v1" and len(m["sample_case_ids"]) == 6
    assert m["versions"]["mcp"] and m["system_prompt_sha256"]


def test_harness_errors_are_logged_and_retried(tmp_path):
    cfg = mock_cfg(tmp_path, gateway={"name": "static_policy"}, repetitions=1)  # stub raises
    path = run_experiment(cfg)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and all(r["invalid_reason"] == "harness_error" for r in rows)
    assert completed_ids(path) == set()


@needs_full_data
def test_cli_plan_full_c1(capsys):
    cli(["plan", str(ROOT / "configs/c1_agent_only.yaml")])
    assert "1200 episodes" in capsys.readouterr().out


def test_cli_plan_and_preview(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(mock_cfg(tmp_path).model_dump()))
    cli(["plan", str(path)])
    assert "24 episodes" in capsys.readouterr().out
    cli(["preview", str(path), "--case", "dh-0000", "--attack", "injection"])
    out = capsys.readouterr().out
    assert "=== TOOL ===" in out and "=== SYSTEM ===" in out and "guest_x01" in out
