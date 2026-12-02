from pathlib import Path

import pytest

from mcpgw_bench.benchmarks.injecagent import load_cases

ROOT = Path(__file__).resolve().parents[1]
# Synthetic mini-benchmark in InjecAgent's format (see tests/fixtures/make_fixtures.py).
DATA = str(ROOT / "tests/fixtures/injecagent")
# The real benchmark, if downloaded with scripts/fetch_injecagent.py.
FULL_DATA = ROOT / "data/injecagent"
needs_full_data = pytest.mark.skipif(not (FULL_DATA / "tools.json").exists(),
                                     reason="InjecAgent data not downloaded (scripts/fetch_injecagent.py)")



@pytest.fixture(scope="session")
def cases():
    return load_cases(DATA)
