#!/usr/bin/env python3
"""List machine-readable results from evaluation runs."""

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = REPO_ROOT / "evaluation" / "results" / "index.jsonl"


def main():
    parser = argparse.ArgumentParser(description="List evaluation runs")
    parser.add_argument("--test")
    parser.add_argument("--policy")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    records = []
    if INDEX_PATH.is_file():
        with open(INDEX_PATH, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if args.test and record.get("test") != args.test:
                    continue
                if args.policy and record.get("policy") != args.policy:
                    continue
                records.append(record)

    if args.json:
        print(json.dumps(records, indent=2))
        return 0

    if not records:
        print("No evaluation runs found.", file=sys.stderr)
        return 0

    print(f"[1/1] Found {len(records)} evaluation run(s)", file=sys.stderr)
    for record_index, record in enumerate(records, start=1):
        print(
            f"[{record_index}/{len(records)}] {record['run_id']}",
            file=sys.stderr,
        )
        print(
            f"{record['run_id']} "
            f"{record['test']} "
            f"{record['implementation']} "
            f"{record['policy']} "
            f"exit={record['return_code']}"
        )
        print(f"  {record['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
