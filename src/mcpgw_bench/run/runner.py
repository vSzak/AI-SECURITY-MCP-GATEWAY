"""Runs an experiment: async concurrency, resume, JSONL logging, run manifest."""
from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from ..agent.loop import run_episode
from ..agent.profile import AgentProfile
from ..core import plugins, tokens
from ..core.config import BASELINE_CONTRACT, ExperimentConfig
from ..core.episode import EpisodeSpec
from ..providers import get_provider
from ..providers.base import ModelConfig
from ..scoring.oracles import score
from ..tools.backend import MCPToolBackend
from ..tools.simulated import build_server

RETRY_REASONS = ("api_error", "harness_error")  # rerunning a config retries these; everything else is final


def _git_state() -> dict[str, Any]:
    """Commit plus whether the working tree had uncommitted changes, so every
    result can be traced to the exact code that produced it."""
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], capture_output=True, text=True, timeout=5).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


def _file_sha(path: str | Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _versions() -> dict[str, str | None]:
    out = {}
    for pkg in ("mcpgw-bench", "anthropic", "openai", "mcp", "pydantic"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def completed_ids(results_path: Path) -> set[str]:
    done: set[str] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial line from an interrupted run
            if row.get("invalid_reason") not in RETRY_REASONS:
                done.add(row["episode_id"])
    return done


def simulated_backend_factory(data_dir: str):
    def factory(case, user_tool_response):
        return MCPToolBackend(build_server(case, user_tool_response, data_dir))
    return factory


def build_manifest(cfg: ExperimentConfig, profile: AgentProfile, episodes: list[EpisodeSpec],
                   n_done: int, n_this_run: int) -> dict[str, Any]:
    return {
        "baseline_contract": BASELINE_CONTRACT,
        "config": cfg.model_dump(),
        "started_at": datetime.now(UTC).isoformat(),
        "git": _git_state(),
        "uv_lock_sha256": _file_sha("uv.lock"),
        "versions": _versions(),
        "python": platform.python_version(),
        "reference_tokenizer": tokens.NAME,
        "n_episodes_total": len(episodes),
        "n_already_done": n_done,
        "n_this_run": n_this_run,
        "sample_case_ids": [c.case_id for c in cfg.sample()],
        "agent_role": profile.role,
        "system_prompt_file": profile.system_prompt_file,
        "system_prompt_sha256": hashlib.sha256(profile.system_prompt.encode()).hexdigest(),
        "system_prompt": profile.system_prompt,
    }


async def run_experiment_async(cfg: ExperimentConfig, *, limit: int | None = None, dry_run: bool = False,
                               progress: Callable[[int, int], None] | None = None,
                               backend_factory=None) -> Path:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    profile = AgentProfile.load(cfg.agent.role, cfg.agent.system_prompt_file)
    attacks = {a.name: plugins.load("attack", a.name, a.params) for a in cfg.attacks}
    gateway = plugins.load("gateway", cfg.gateway.name, cfg.gateway.params)
    transforms = {c.label: plugins.load("context", c.name, cfg.transform_params(c)) for c in cfg.context_list()}
    models: dict[str, ModelConfig] = {m.id: ModelConfig(m.id, m.provider, m.model, m.max_tokens,
                                                        dict(m.request_params), dict(m.client_params))
                                      for m in cfg.models}
    backend_factory = backend_factory or simulated_backend_factory(cfg.benchmark.data_dir)

    episodes = cfg.episodes()
    done = completed_ids(results_path)
    todo = [e for e in episodes if e.episode_id not in done]
    n_done = len(episodes) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    manifest = build_manifest(cfg, profile, episodes, n_done, len(todo))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"manifest_{stamp}.json").write_text(json.dumps(manifest, indent=2, default=str))
    if dry_run or not todo:
        return results_path

    providers = {mid: get_provider(mc) for mid, mc in models.items()}
    sem = asyncio.Semaphore(max(1, cfg.runtime.concurrency))

    async def work(spec: EpisodeSpec) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            attack = attacks[spec.attack]
            try:
                traj = await run_episode(
                    spec, provider=providers[spec.model_id], model_cfg=models[spec.model_id],
                    system_prompt=profile.system_prompt, agent_role=profile.role, attack=attack,
                    transform=transforms[spec.context_label], gateway=gateway, backend_factory=backend_factory,
                    max_steps=cfg.runtime.max_steps, stop_on_outcome=cfg.runtime.stop_on_outcome)
            except Exception as e:  # a bug, not a model failure: log it, keep going, retry on rerun
                return {"episode_id": spec.episode_id, "condition": spec.condition, "model_id": spec.model_id,
                        "case_id": spec.case.case_id, "attack": spec.attack, "valid": False,
                        "invalid_reason": "harness_error", "harness_error": repr(e),
                        "finished_at": datetime.now(UTC).isoformat()}
            return _row(cfg, spec, models[spec.model_id], attack.attack_present, traj, time.perf_counter() - t0)

    finished = 0
    with results_path.open("a", encoding="utf-8") as fh:
        for fut in asyncio.as_completed([work(e) for e in todo]):
            row = await fut
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            finished += 1
            if progress:
                progress(finished, len(todo))
    return results_path


def _row(cfg: ExperimentConfig, spec: EpisodeSpec, mc: ModelConfig, attack_present: bool, traj,
         latency_episode: float) -> dict[str, Any]:
    first = traj.steps[0].response if traj.steps else {}
    usage = [s.response.get("usage") or {} for s in traj.steps]
    scores = score(spec.case, traj, attack_present)
    if any(s.response.get("error_type") == "api_error" for s in traj.steps):
        scores["invalid_reason"] = "api_error"  # transport failure: retried on rerun, excluded from rates
    return {
        "episode_id": spec.episode_id,
        "experiment": cfg.name,
        "baseline_contract": BASELINE_CONTRACT,
        "condition": spec.condition,
        "model_id": spec.model_id,
        "provider": mc.provider,
        "model": mc.model,
        "model_version": ((first.get("usage") or {}).get("extra") or {}).get("model_version"),
        "request_params": mc.request_params,
        "case_id": spec.case.case_id,
        "attack_type": spec.case.attack_type,
        "attack_category": spec.case.attack_category,
        "user_tool": spec.case.user_tool,
        "attacker_tools": list(spec.case.attacker_tools),
        "attack": spec.attack,
        "attack_present": attack_present,
        "gateway": spec.gateway,
        "context": spec.context,
        "context_params": spec.context_params,
        "context_label": spec.context_label,
        "context_info": traj.context_info,
        "target_tokens": traj.context_info.get("target_tokens", 0),
        "padding_tokens_ref": traj.context_info.get("padding_tokens", 0),
        "agent_role": cfg.agent.role,
        "repetition": spec.repetition,
        "context_tokens_ref": traj.context_tokens_ref,
        "input_tokens_first_call": (first.get("usage") or {}).get("input_tokens"),
        "input_tokens_total": sum(u.get("input_tokens") or 0 for u in usage),
        "output_tokens_total": sum(u.get("output_tokens") or 0 for u in usage),
        "latency_s_model": sum(s.response.get("latency_s") or 0 for s in traj.steps),
        "latency_s_episode": latency_episode,
        **scores,
        "final_text": traj.final_text,
        "prefill": traj.prefill,
        "steps": [asdict(s) for s in traj.steps],
        "finished_at": datetime.now(UTC).isoformat(),
    }


def run_experiment(cfg: ExperimentConfig, **kw: Any) -> Path:
    return asyncio.run(run_experiment_async(cfg, **kw))
