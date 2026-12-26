#!/usr/bin/env python3
"""Run the hybrid_test1_baseline through the existing run_simulation.py."""

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import uuid
import shutil
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: python -m pip install PyYAML") from exc

try:
    from .init import (
        CONFIG_PATH,
        REPO_ROOT,
        inspect_session_file,
        load_config,
        prepare_missing,
        read_manifest_status,
        validate_config,
    )
except ImportError:
    from init import (
        CONFIG_PATH,
        REPO_ROOT,
        inspect_session_file,
        load_config,
        prepare_missing,
        read_manifest_status,
        validate_config,
    )


TEST_DIR = CONFIG_PATH.parent
RESULTS_DIR = TEST_DIR.parents[1] / "results" / TEST_DIR.name


def git_value(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def relevant_environment(config):
    names = (
        "VLLM_USE_V1",
        "VLLM_PLATFORM",
        "PYTHONHASHSEED",
        "SimpleHYBRID_Disable_Single_Time_Decay",
        "SimpleHYBRID_Disable_HIT_EFFICIENCY",
    )
    result = {name: os.environ.get(name) for name in names}
    result.update(config.get("environment", {}))
    result["SimpleHYBRID_Disable_Single_Time_Decay"] = "0"
    result["SimpleHYBRID_Disable_HIT_EFFICIENCY"] = "0"
    return result


def normalized_metrics(summary):
    hit = summary.get("hit_rate_summary", {})
    return {
        "global_hit_rate": hit.get("global_hit_rate"),
        "average_hit_rate": hit.get("average_hit_rate"),
        "global_hit_tokens": hit.get("global_hit_tokens_num"),
        "global_tokens": hit.get("global_tokens"),
        "total_requests": hit.get("total_requests"),
        "simulation_time": summary.get("simulation_time"),
        "global_time": summary.get("global_time"),
    }


def update_run_index(run_dir, metadata, return_code):
    index_path = run_dir.parents[1] / "index.jsonl"
    record = {
        "run_id": metadata["run_id"],
        "test": TEST_DIR.name,
        "implementation": metadata["implementation"],
        "policy": metadata["policy"],
        "return_code": return_code,
        "run_dir": str(run_dir),
        "timestamp": metadata["run_id"].split("-", 1)[0],
    }
    with open(index_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def make_run_id(implementation, policy):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    label = f"{implementation}-{policy}".replace("/", "-").replace(" ", "-")
    return f"{stamp}-{label}-{suffix}"


def validate_run_id(run_id):
    if not run_id or run_id in (".", ".."):
        return False
    if "/" in run_id or "\\" in run_id:
        return False
    return all(char.isalnum() or char in "-_." for char in run_id)


def write_resolved_tasks(run_dir, config):
    resolved = {"tasks": []}
    for task in config["tasks"]:
        item = {key: value for key, value in task.items()
                if key != "raw_preparation"}
        data_path = Path(item["data_path"])
        if not data_path.is_absolute():
            item["data_path"] = str(REPO_ROOT / data_path)
        resolved["tasks"].append(item)

    path = run_dir / "tasks_config.yaml"
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Run or dry-run the hybrid test1 baseline")
    parser.add_argument("--implementation", default="unicache-baseline")
    parser.add_argument(
        "--policy",
        default="SimpleHYBRID",
        choices=[
            "SimpleHYBRID",
            "SimpleHYBRID-OPT",
            "LRU",
            "LFU",
            "FIFO",
            "WA",
            "LeCaR",
            "ARC",
        ],
    )
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--prepare-missing",
        action="store_true",
        help="Run dependency-aware preparation stages before the simulation",
    )
    args = parser.parse_args()

    config = load_config()
    print("[run 1/4] Loaded test configuration", file=sys.stderr)
    if args.prepare_missing and not args.dry_run:
        print("[run 2/4] Preparing missing dataset stages", file=sys.stderr)
        actions = prepare_missing(config, REPO_ROOT, dry_run=False)
        if actions:
            for action in actions:
                if action["action"] == "missing":
                    print(
                        f"Cannot prepare {action['task']}: "
                        f"{action['error']}"
                    )
                    return 1
    else:
        print("[run 2/4] Skipping preparation", file=sys.stderr)
    errors = validate_config(
        config,
        require_session_data=not args.dry_run,
        require_model_weights=False,
    )
    if errors:
        print("Cannot run: baseline setup validation failed.")
        for error in errors:
            print(f"  - {error}")
        return 1

    for task_index, task in enumerate(config["tasks"], start=1):
        print(
            f"[run 3/4] Checking task "
            f"{task_index}/{len(config['tasks'])}: {task['name']}",
            file=sys.stderr,
        )
        data_path = REPO_ROOT / task["data_path"]
        if args.dry_run:
            continue
        session_status = inspect_session_file(data_path)
        if not session_status["valid"]:
            print(f"Cannot run: invalid session data for {task['name']}: "
                  f"{session_status['error']}")
            return 1
        if not args.dry_run:
            manifest_status = read_manifest_status(
                task,
                data_path,
                REPO_ROOT,
                config["tokenizer"]["id"],
            )
            if manifest_status["status"] != "valid":
                print(
                    f"Cannot run: provenance manifest for {task['name']} "
                    f"is {manifest_status['status']}"
                )
                return 1

    simulator = config["simulator"]
    policy = args.policy
    if args.policy != "SimpleHYBRID":
        policy = args.policy
    run_id = args.run_id or make_run_id(args.implementation, policy)
    if not validate_run_id(run_id):
        print("Invalid --run-id: use only letters, numbers, '.', '_', and '-'")
        return 1
    run_dir = RESULTS_DIR / run_id
    print(f"[run 4/4] Starting simulation output: {run_dir}", file=sys.stderr)

    resolved_tasks = run_dir / "resolved_tasks.yaml"
    if args.dry_run:
        resolved = {"tasks": []}
        for task in config["tasks"]:
            item = {key: value for key, value in task.items()
                    if key != "raw_preparation"}
            item["data_path"] = str(REPO_ROOT / item["data_path"])
            resolved["tasks"].append(item)
    else:
        resolved = {"tasks": []}
        for task in config["tasks"]:
            item = {key: value for key, value in task.items()
                    if key != "raw_preparation"}
            item["data_path"] = str(REPO_ROOT / item["data_path"])
            resolved["tasks"].append(item)

    command = [
        sys.executable,
        str(REPO_ROOT / "run_simulation.py"),
        "--device",
        simulator["device"],
        "--model",
        str(REPO_ROOT / simulator["model"]),
        "--max-num-seqs",
        str(simulator["max_num_seqs"]),
        "--max-model-len",
        str(simulator["max_model_len"]),
        "--block-size",
        str(simulator["block_size"]),
        "--enable-prefix-caching",
        "--simulator-enable-virtual-time",
        "--simulator-num-gpu-blocks",
        str(simulator["num_gpu_blocks"]),
        "--simulator-num-cpu-blocks",
        str(simulator["num_cpu_blocks"]),
        "--eviction-policy",
        policy,
        "--simulator-ttft",
        simulator["ttft"],
        "--simulator-tpot",
        str(simulator["tpot"]),
        "--log-level",
        "WARNING",
        "--simulator-output-dir",
        str(run_dir / "simulator_output"),
        "--simulator-task-config",
        str(resolved_tasks),
    ]

    metadata = {
        "run_id": run_id,
        "implementation": args.implementation,
        "policy": policy,
        "model": config["model"],
        "tokenizer": config["tokenizer"],
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "python": platform.python_version(),
        },
        "packages": {
            "pyyaml": package_version("PyYAML"),
            "transformers": package_version("transformers"),
            "torch": package_version("torch"),
            "numpy": package_version("numpy"),
        },
        "git": {
            "commit": git_value("rev-parse", "HEAD"),
            "dirty": bool(git_value("status", "--porcelain")),
            "status": git_value("status", "--porcelain"),
        },
        "environment": relevant_environment(config),
        "test_environment": config.get("environment", {}),
        "command": command,
        "config": config,
    }

    if args.dry_run:
        print(json.dumps({
            "run_dir": str(run_dir),
            "resolved_tasks": resolved,
            "command": command,
            "metadata": metadata,
        }, indent=2))
        return 0

    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "dataset_manifests").mkdir()
    resolved_config = dict(config)
    resolved_config["simulator"] = dict(config["simulator"])
    resolved_config["simulator"]["eviction_policy"] = policy
    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved_config, handle, sort_keys=False)
    with open(run_dir / "resolved_tasks.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    resolved_tasks = run_dir / "resolved_tasks.yaml"
    command[-1] = str(resolved_tasks)
    command[-3] = str(run_dir / "simulator_output")
    metadata["command"] = command
    metadata["config"] = resolved_config
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    for task in config["tasks"]:
        data_path = REPO_ROOT / task["data_path"]
        manifest = data_path.with_name(data_path.name + ".manifest.json")
        if manifest.is_file():
            shutil.copy2(
                manifest,
                run_dir / "dataset_manifests" / manifest.name,
            )

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = config["environment"].get("PYTHONHASHSEED", "0")
    env["VLLM_USE_V1"] = config["environment"].get("VLLM_USE_V1", "0")
    env.pop("SimpleHYBRID_Disable_Single_Time_Decay", None)
    env.pop("SimpleHYBRID_Disable_HIT_EFFICIENCY", None)

    print("Running:")
    print(" ".join(command))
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
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        metrics = normalized_metrics(summary)
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump({
                "raw_summary": summary,
                "normalized": metrics,
            }, handle, indent=2)
        break

    with open(run_dir / "exit_code.txt", "w", encoding="utf-8") as handle:
        handle.write(str(return_code))
    update_run_index(run_dir, metadata, return_code)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
