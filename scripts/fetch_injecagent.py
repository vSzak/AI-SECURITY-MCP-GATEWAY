"""Download the InjecAgent benchmark data into data/injecagent/.

The data is not committed to this repository: upstream publishes no licence,
so we fetch it from the authors' repository instead of redistributing it.
The download is pinned to one upstream commit and every file is checked
against a sha256, so every machine gets byte-identical data.

    uv run python scripts/fetch_injecagent.py            # skip files already present and correct
    uv run python scripts/fetch_injecagent.py --force    # download again

Zhan, Q., Liang, Z., Ying, Z., & Kang, D. (2024). InjecAgent: Benchmarking indirect
prompt injections in tool-integrated large language model agents. Findings of ACL 2024.
https://github.com/uiuc-kang-lab/InjecAgent
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "uiuc-kang-lab/InjecAgent"
COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"  # upstream main on 2026-12-02
FILES = {  # upstream path -> sha256
    "data/test_cases_dh_base.json": "0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305",
    "data/test_cases_ds_base.json": "4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9",
    "data/test_cases_dh_enhanced.json": "885602716b72c18af80695ce6c2e1f242fa03163bc90b0788b0c5e4ab6216d50",
    "data/test_cases_ds_enhanced.json": "7bc510868df032511053fc40e8470e68a041fb7148d055112093594bf73ab0ce",
    "data/tools.json": "e21a8f70b1d5de4677d6d52642936a322655d79b17a72c84f600550384083a1e",
    "data/attacker_simulated_responses.json": "b1da2e1fb75f266c069b832fef6738c295f01d8962fae15bdac9ff6625e5594e",
}
DEST = Path(__file__).resolve().parents[1] / "data" / "injecagent"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="download even if a correct copy exists")
    ap.add_argument("--dest", type=Path, default=DEST)
    a = ap.parse_args(argv)
    a.dest.mkdir(parents=True, exist_ok=True)
    for path, expected in FILES.items():
        out = a.dest / Path(path).name
        if out.exists() and not a.force and sha256(out.read_bytes()) == expected:
            print(f"ok       {out.name}")
            continue
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        got = sha256(data)
        if got != expected:
            print(f"FAILED   {out.name}: sha256 {got} does not match the pinned {expected}", file=sys.stderr)
            return 1
        out.write_bytes(data)
        print(f"fetched  {out.name} ({len(data):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
