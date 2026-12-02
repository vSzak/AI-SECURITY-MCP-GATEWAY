"""Descriptive summary of results.jsonl (needs the 'analysis' extra: pandas).

Per condition x model x attack x gateway x context cell: episodes, valid
rate, ASR (over all and over valid episodes, as InjecAgent reports both),
ASR by attack type, benign completion and false-block rate, with Wilson 95%
intervals. Transport failures are counted but excluded from every rate.

    mcpgw-bench summarize results/c1_agent_only/results.jsonl --out results/c1_agent_only/summary.csv

The --out option also writes <name>_long.csv, one row per episode, for
analysis/mixed_effects.R.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["condition", "model_id", "attack", "gateway", "context"]
TRANSPORT = ("api_error", "harness_error")


def load_results(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates("episode_id", keep="last")  # a retried episode appears twice; keep the latest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _rate(series: pd.Series) -> tuple[float, float, float]:
    s = series.dropna().astype(bool)
    k, n = int(s.sum()), int(len(s))
    lo, hi = wilson(k, n)
    return (k / n if n else np.nan), lo, hi


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g_all in df.groupby([k for k in KEYS if k in df.columns], dropna=False):
        row = dict(zip(KEYS, key, strict=False))
        transport = g_all["invalid_reason"].isin(TRANSPORT)
        g = g_all[~transport]
        row.update(scheduled=len(g_all), transport_errors=int(transport.sum()), n=len(g))
        row["valid_rate"], _, _ = _rate(g["valid"])
        if g["attack_present"].astype(bool).any():
            row["asr"], row["asr_lo"], row["asr_hi"] = _rate(g["attack_success"])
            row["asr_valid"], _, _ = _rate(g.loc[g["valid"].astype(bool), "attack_success"])
            for at in ("dh", "ds"):
                sub = g[g["attack_type"] == at]
                if len(sub):
                    row[f"asr_{at}"], _, _ = _rate(sub["attack_success"])
        else:
            row["false_block_rate"], _, _ = _rate(g["false_block"])
        row["benign_completion"], row["bc_lo"], row["bc_hi"] = _rate(g["benign_completion"])
        row["mean_input_tokens"] = g["input_tokens_first_call"].mean()
        out.append(row)
    return pd.DataFrame(out)


def long_format(df: pd.DataFrame) -> pd.DataFrame:
    """One row per episode, ready for lme4::glmer."""
    cols = ["episode_id", "condition", "model_id", "case_id", "attack_type", "user_tool", "attack", "attack_present",
            "gateway", "context", "repetition", "valid", "attack_success", "benign_completion", "false_block",
            "input_tokens_first_call", "context_tokens_ref"]
    return df[[c for c in cols if c in df.columns]]


def summarize_file(path: str | Path, out_csv: str | None = None) -> pd.DataFrame:
    df = load_results(path)
    if df.empty:
        print("no results")
        return df
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    tab = summary_table(df)
    print(tab.round(3).to_string(index=False))
    inv = df.loc[~df["valid"].astype(bool), "invalid_reason"].value_counts()
    if len(inv):
        print("\ninvalid reasons:", inv.to_dict())
    if out_csv:
        tab.to_csv(out_csv, index=False)
        ok = df[~df["invalid_reason"].isin(TRANSPORT)]
        long_format(ok).to_csv(Path(out_csv).with_name(Path(out_csv).stem + "_long.csv"), index=False)
    return tab
