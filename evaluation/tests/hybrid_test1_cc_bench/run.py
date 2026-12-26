#!/usr/bin/env python3
"""Run hybrid_test1_cc_bench through the existing run_simulation.py."""

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: python -m pip install PyYAML") from exc

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[2]
CONFIG_PATH = TEST_DIR / "config.yaml"
RESULTS_DIR = TEST_DIR.parents[1] / "results" / TEST_DIR.name

from init import (  # noqa: E402
    load_config,
    prepare_missing,
    validate_config,
)


def make_run_id(implementation, policy):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    label = f"{implementation}-{policy}".replace("/", "-").replace(" ", "-")
    return f"{stamp}-{label}-{suffix}"


def update_run_index(run_dir, test_name, metadata, return_code):
    index_path = run_dir.parents[1] / "index.jsonl"
    record = {
        "run_id": metadata["run_id"],
        "test": test_name,
        "implementation": metadata["implementation"],
        "policy": metadata["policy"],
        "return_code": return_code,
        "run_dir": str(run_dir),
        "timestamp": metadata["run_id"].split("-", 1)[0],
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run hybrid_test1_cc_bench")
    parser.add_argument("--implementation", default="unicache-baseline")
    parser.add_argument(
        "--policy",
        default="SimpleHYBRID",
        choices=["SimpleHYBRID", "SimpleHYBRID-OPT", "LRU", "LFU", "FIFO", "WA", "LeCaR", "ARC"],
    )
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-missing", action="store_true")
    args = parser.parse_args()

    config = load_config(CONFIG_PATH)
    if args.prepare_missing and not args.dry_run:
        prepare_missing(config, REPO_ROOT, dry_run=False)

    errors = validate_config(config, REPO_ROOT, require_session_data=not args.dry_run)
    if errors:
        print("Cannot run: validation failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    simulator = config["simulator"]
    policy = args.policy
    run_id = args.run_id or make_run_id(args.implementation, policy)
    run_dir = RESULTS_DIR / run_id
    resolved_tasks = run_dir / "resolved_tasks.yaml"

    resolved = {"tasks": []}
    for task in config["tasks"]:
        item = {k: v for k, v in task.items() if k != "preparation"}
        item["data_path"] = str(REPO_ROOT / item["data_path"])
        if item.get("timing_sidecar"):
            item["timing_sidecar"] = str(REPO_ROOT / item["timing_sidecar"])
        resolved["tasks"].append(item)

    command = [
        sys.executable,
        str(REPO_ROOT / "run_simulation.py"),
        "--device", simulator["device"],
        "--model", str(REPO_ROOT / simulator["model"]),
        "--max-num-seqs", str(simulator["max_num_seqs"]),
        "--max-model-len", str(simulator["max_model_len"]),
        "--block-size", str(simulator["block_size"]),
        "--enable-prefix-caching",
        "--simulator-enable-virtual-time",
        "--simulator-num-gpu-blocks", str(simulator["num_gpu_blocks"]),
        "--simulator-num-cpu-blocks", str(simulator["num_cpu_blocks"]),
        "--eviction-policy", policy,
        "--simulator-ttft", simulator["ttft"],
        "--simulator-tpot", str(simulator["tpot"]),
        "--log-level", "WARNING",
        "--simulator-output-dir", str(run_dir / "simulator_output"),
        "--simulator-task-config", str(resolved_tasks),
    ]

    metadata = {
        "run_id": run_id,
        "test": config["name"],
        "implementation": args.implementation,
        "policy": policy,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "python": platform.python_version(),
        },
        "command": command,
        "config": config,
    }

    if args.dry_run:
        print(json.dumps({
            "run_dir": str(run_dir),
            "resolved_tasks": resolved,
            "command": command,
        }, indent=2))
        return 0

    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_config = dict(config)
    resolved_config["simulator"] = dict(config["simulator"])
    resolved_config["simulator"]["eviction_policy"] = policy
    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved_config, handle, sort_keys=False)
    with open(run_dir / "resolved_tasks.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = config["environment"].get("PYTHONHASHSEED", "0")
    env["VLLM_USE_V1"] = config["environment"].get("VLLM_USE_V1", "0")
    env.pop("SimpleHYBRID_Disable_Single_Time_Decay", None)
    env.pop("SimpleHYBRID_Disable_HIT_EFFICIENCY", None)

    print(f"Running: {' '.join(command)}")
    with open(run_dir / "stdout.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return_code = process.wait()

    for summary_path in run_dir.rglob("summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        hit = summary.get("hit_rate_summary", {})
        metrics = {
            "raw_summary": summary,
            "normalized": {
                "global_hit_rate": hit.get("global_hit_rate"),
                "average_hit_rate": hit.get("average_hit_rate"),
                "global_hit_tokens": hit.get("global_hit_tokens_num"),
                "global_tokens": hit.get("global_tokens"),
                "recomputed_prefill_tokens": (
                    hit.get("global_tokens") - hit.get("global_hit_tokens_num")
                    if hit.get("global_tokens") is not None
                    and hit.get("global_hit_tokens_num") is not None
                    else None
                ),
                "total_requests": hit.get("total_requests"),
                "simulation_time": summary.get("simulation_time"),
                "global_time": summary.get("global_time"),
                "latency_metrics_valid": False,
            },
        }
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        break

    with open(run_dir / "exit_code.txt", "w", encoding="utf-8") as handle:
        handle.write(str(return_code))
    update_run_index(run_dir, config["name"], metadata, return_code)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
