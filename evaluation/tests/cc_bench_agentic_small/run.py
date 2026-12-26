#!/usr/bin/env python3
"""Run the smaller CC-Bench agentic evaluation test through run_simulation.py."""

import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
SHARED_DIR = TEST_DIR.parent / "cc_bench_agentic"
CONFIG_PATH = TEST_DIR / "config.yaml"
RESULTS_DIR = TEST_DIR.parents[1] / "results" / TEST_DIR.name

if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from run import run_test  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(run_test(CONFIG_PATH, RESULTS_DIR))
