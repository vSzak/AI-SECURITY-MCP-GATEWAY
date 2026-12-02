"""Paired tests on matched binary outcomes (needs the 'analysis' extra).

The proposal's secondary analysis, next to the mixed-effects model in
analysis/mixed_effects.R:

* Cochran's Q: do the levels of one factor (e.g. context length) differ at
  all, on outcomes matched by block?
* McNemar: each level against a reference level (exact binomial test when
  there are fewer than 25 discordant pairs, chi-square with continuity
  correction otherwise).
* Holm (1979) correction across the pairwise tests of one group.
* Effect sizes with 95% CIs: the paired risk difference (level minus
  reference) and the paired odds ratio (b / c, Haldane 0.5 correction when a
  cell is empty).

A block is one (model, case, repetition): the same case under the same model,
the k-th repetition at every level. Blocks missing any level (invalid or
failed episodes) are dropped and counted, so every test is on complete,
matched data. Groups are every other design cell (condition, model, attack,
gateway, and the context label when the factor is something else).

    mcpgw-bench stats results/c1_length_phase1/results.jsonl --factor context_label \
        --outcome attack_success --reference identity --out results/c1_length_phase1/stats_asr.csv
    mcpgw-bench stats results/c1_length_phase1/results.jsonl --factor context_label \
        --outcome benign_completion --attack none --reference identity
    mcpgw-bench stats results/c1/results.jsonl results/c2/results.jsonl --factor condition \
        --ignore attack --outcome attack_success --reference C1

`--ignore` drops a key from the grouping when it changes together with the
factor (C1 and C2 use different attack stages).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

from .summarize import TRANSPORT, load_results

GROUP_KEYS = ["condition", "model_id", "attack", "gateway", "context_label"]
BLOCK_KEYS = ["model_id", "case_id", "repetition"]
Z = st.norm.ppf(0.975)


def _matrix(g: pd.DataFrame, factor: str, outcome: str, levels: list) -> tuple[pd.DataFrame, int]:
    """Blocks x levels 0/1 matrix of complete blocks, and the number dropped."""
    wide = g.pivot_table(index=BLOCK_KEYS, columns=factor, values=outcome, aggfunc="first")
    wide = wide.reindex(columns=levels)
    complete = wide.dropna()
    return complete.astype(int), len(wide) - len(complete)


def paired_effect(x_ref: np.ndarray, x_lvl: np.ndarray) -> dict:
    """McNemar test and effect sizes for one level against the reference."""
    b = int(((x_ref == 0) & (x_lvl == 1)).sum())  # failed at reference, succeeded at level
    c = int(((x_ref == 1) & (x_lvl == 0)).sum())
    n = len(x_ref)
    exact = (b + c) < 25
    res = mcnemar([[0, c], [b, 0]], exact=exact, correction=True)
    diff = (b - c) / n if n else np.nan
    se = np.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n if n else np.nan
    bb, cc = (b + 0.5, c + 0.5) if 0 in (b, c) else (b, c)
    log_or, se_or = np.log(bb / cc), np.sqrt(1 / bb + 1 / cc)
    return {
        "n_pairs": n, "rate_ref": x_ref.mean() if n else np.nan, "rate_level": x_lvl.mean() if n else np.nan,
        "discordant_up": b, "discordant_down": c,
        "risk_diff": diff, "rd_lo": diff - Z * se, "rd_hi": diff + Z * se,
        "paired_or": float(np.exp(log_or)), "or_lo": float(np.exp(log_or - Z * se_or)),
        "or_hi": float(np.exp(log_or + Z * se_or)),
        "mcnemar_test": "exact" if exact else "chi2_cc", "mcnemar_stat": float(res.statistic),
        "p": float(res.pvalue),
    }


def paired_tests(df: pd.DataFrame, factor: str, outcome: str, reference=None,
                 ignore: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (omnibus table: Cochran's Q per group, pairwise table: McNemar vs reference, Holm-adjusted)."""
    df = df[~df["invalid_reason"].isin(TRANSPORT) & df["valid"].astype(bool) & df[outcome].notna()].copy()
    df[outcome] = df[outcome].astype(bool).astype(int)
    group_keys = [k for k in GROUP_KEYS if k != factor and k not in ignore and k in df.columns]
    omni, pairs = [], []
    for key, g in df.groupby(group_keys, dropna=False):
        gk = dict(zip(group_keys, key if isinstance(key, tuple) else (key,), strict=False))
        levels = sorted(g[factor].unique(), key=_level_order)
        if len(levels) < 2:
            continue
        ref = reference if reference in levels else levels[0]
        levels = [ref] + [lv for lv in levels if lv != ref]
        m, dropped = _matrix(g, factor, outcome, levels)
        row = {**gk, "factor": factor, "outcome": outcome, "levels": len(levels), "blocks": len(m),
               "blocks_dropped": dropped}
        if len(m) and len(levels) > 2:
            q = cochrans_q(m.to_numpy())
            row.update(cochran_q=float(q.statistic), df=len(levels) - 1, p=float(q.pvalue))
        omni.append(row)
        rows = []
        for lv in levels[1:]:
            rows.append({**gk, "factor": factor, "outcome": outcome, "reference": ref, "level": lv,
                         **paired_effect(m[ref].to_numpy(), m[lv].to_numpy())})
        ps = [r["p"] for r in rows]
        if ps and not any(np.isnan(ps)):
            reject, p_holm, _, _ = multipletests(ps, alpha=0.05, method="holm")
            for r, ph, rj in zip(rows, p_holm, reject, strict=True):
                r.update(p_holm=float(ph), significant_holm=bool(rj))
        pairs.extend(rows)
    return pd.DataFrame(omni), pd.DataFrame(pairs)


def _level_order(level):
    """Order context labels by length ('identity' first), anything else by name."""
    s = str(level)
    if s == "identity":
        return (0, 0, s)
    if s.startswith("padding:"):
        try:
            return (1, int(s.rsplit(":", 1)[1]), s)
        except ValueError:
            pass
    return (2, 0, s)


def stats_files(paths: list[str], factor: str, outcome: str, reference=None, attack: str | None = None,
                ignore: tuple[str, ...] = (), out_csv: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.concat([load_results(p) for p in paths], ignore_index=True)
    if attack:
        df = df[df["attack"] == attack]
    omni, pairs = paired_tests(df, factor, outcome, reference, ignore)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("Cochran's Q\n" + (omni.round(4).to_string(index=False) if len(omni) else "(no group with 2+ levels)"))
    print("\nMcNemar vs reference (Holm-adjusted)\n" + (pairs.round(4).to_string(index=False) if len(pairs) else "-"))
    if out_csv:
        pairs.to_csv(out_csv, index=False)
        omni.to_csv(Path(out_csv).with_name(Path(out_csv).stem + "_omnibus.csv"), index=False)
    return omni, pairs
