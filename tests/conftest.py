from pathlib import Path

import pytest

from mcpgw_bench.benchmarks.injecagent import load_cases

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data/injecagent")



@pytest.fixture(scope="session")
def cases():
    return load_cases(DATA)
