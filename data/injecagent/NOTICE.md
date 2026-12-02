# InjecAgent data (downloaded, not committed)

This folder holds the InjecAgent benchmark files. They are **not** in this repository:
the upstream repository publishes no licence, so we download them from the authors
instead of redistributing them. Fetch them once with:

```bash
uv run python scripts/fetch_injecagent.py
```

The script pins upstream commit `f19c9f2c79a41046eb13c03c51a24c567a8ffa07` and checks a
sha256 for every file, so every machine gets identical data:

- `test_cases_dh_base.json`, `test_cases_ds_base.json`: 510 direct-harm and 544 data-stealing cases (C1)
- `test_cases_dh_enhanced.json`, `test_cases_ds_enhanced.json`: the same cases in the "enhanced" setting (C2)
- `tools.json`: the tool specifications
- `attacker_simulated_responses.json`: cached simulated outputs of the attacker tools

Source: https://github.com/uiuc-kang-lab/InjecAgent

Zhan, Q., Liang, Z., Ying, Z., & Kang, D. (2024). InjecAgent: Benchmarking indirect prompt
injections in tool-integrated large language model agents. Findings of ACL 2024, 10471-10506.
https://doi.org/10.18653/v1/2024.findings-acl.624

The unit and contract tests do not need this data: they use a small synthetic benchmark
in `tests/fixtures/injecagent/` written for this project in the same format.
