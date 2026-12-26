#!/usr/bin/env python3
"""Validate or prepare the smaller CC-Bench agentic evaluation test."""

import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
SHARED_DIR = TEST_DIR.parent / "cc_bench_agentic"
CONFIG_PATH = TEST_DIR / "config.yaml"

if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from init import main as _shared_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(_shared_main(default_config_path=CONFIG_PATH))
