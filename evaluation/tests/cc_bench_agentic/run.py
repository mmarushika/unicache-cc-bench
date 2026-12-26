#!/usr/bin/env python3
"""Run a CC-Bench agentic evaluation test through the unmodified run_simulation.py."""

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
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


def normalized_metrics(summary, config):
    hit = summary.get("hit_rate_summary", {})
    sim_data = summary.get("simulator_data", {})
    prov = config.get("dataset_provenance", {})
    return {
        "global_hit_rate": hit.get("global_hit_rate"),
        "average_hit_rate": hit.get("average_hit_rate"),
        "global_hit_tokens": hit.get("global_hit_tokens_num"),
        "global_tokens": hit.get("global_tokens"),
        "recomputed_prefill_tokens": (
            (hit.get("global_tokens") - hit.get("global_hit_tokens_num"))
            if (
                hit.get("global_tokens") is not None
                and hit.get("global_hit_tokens_num") is not None
            )
            else None
        ),
        "total_requests": hit.get("total_requests"),
        "loaded_sessions": sim_data.get("max_records"),
        "simulation_time": summary.get("simulation_time"),
        "global_time": summary.get("global_time"),
        "timing_mode": prov.get("timing_mode", "synthetic"),
        "latency_metrics_valid": False,
        "latency_note": (
            "Virtual prefill time in vllm/simulator/simulator.py uses total "
            "prompt length without subtracting cached tokens; report hit-rate "
            "metrics only."
        ),
    }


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
    return all(ch.isalnum() or ch in "-_." for ch in run_id)


def run_test(config_path=CONFIG_PATH, results_dir=RESULTS_DIR, argv=None):
    parser = argparse.ArgumentParser(description="Run CC-Bench agentic evaluation test")
    parser.add_argument("--implementation", default="unicache-baseline")
    parser.add_argument(
        "--policy",
        default="SimpleHYBRID",
        choices=["SimpleHYBRID", "SimpleHYBRID-OPT", "LRU", "LFU", "FIFO", "WA", "LeCaR", "ARC"],
    )
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-missing", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(config_path)
    test_name = config["name"]
    print(f"[run 1/4] Loaded test configuration: {test_name}", file=sys.stderr)
    if args.prepare_missing and not args.dry_run:
        print("[run 2/4] Preparing missing dataset stages", file=sys.stderr)
        prepare_missing(config, REPO_ROOT, dry_run=False)
    else:
        print("[run 2/4] Skipping preparation", file=sys.stderr)

    errors = validate_config(config, REPO_ROOT, require_session_data=not args.dry_run)
    if errors:
        print("Cannot run: setup validation failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    simulator = config["simulator"]
    max_model_len = simulator["max_model_len"]
    session_summaries = {}
    for task in config["tasks"]:
        data_path = REPO_ROOT / task["data_path"]
        if args.dry_run:
            continue
        info = inspect_session_file(data_path, max_model_len=max_model_len)
        if not info["valid"]:
            print(f"Cannot run: invalid session data for {task['name']}: {info['error']}")
            return 1
        mstatus = read_manifest_status(
            task, data_path, REPO_ROOT, config["tokenizer"]["id"], max_model_len
        )
        if mstatus["status"] != "valid":
            print(f"Cannot run: manifest for {task['name']} is {mstatus['status']}")
            return 1
        session_summaries[task["name"]] = info

    policy = args.policy
    run_id = args.run_id or make_run_id(args.implementation, policy)
    if not validate_run_id(run_id):
        print("Invalid --run-id: use only letters, numbers, '.', '_', and '-'")
        return 1
    run_dir = results_dir / run_id
    resolved_tasks = run_dir / "resolved_tasks.yaml"
    resolved = {"tasks": []}
    for task in config["tasks"]:
        item = {k: v for k, v in task.items() if k != "preparation"}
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
        "test": test_name,
        "implementation": args.implementation,
        "policy": policy,
        "model": config["model"],
        "tokenizer": config["tokenizer"],
        "dataset_provenance": config.get("dataset_provenance", {}),
        "session_summaries": session_summaries,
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
            "datasets": package_version("datasets"),
        },
        "git": {
            "commit": git_value("rev-parse", "HEAD"),
            "dirty": bool(git_value("status", "--porcelain")),
        },
        "environment": {
            "VLLM_USE_V1": config["environment"].get("VLLM_USE_V1", "0"),
            "PYTHONHASHSEED": config["environment"].get("PYTHONHASHSEED", "0"),
        },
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
    metadata["config"] = resolved_config
    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved_config, handle, sort_keys=False)
    with open(run_dir / "resolved_tasks.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    for task in config["tasks"]:
        data_path = REPO_ROOT / task["data_path"]
        manifest = data_path.with_name(data_path.name + ".manifest.json")
        if manifest.is_file():
            shutil.copy2(manifest, run_dir / "dataset_manifests" / manifest.name)

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = config["environment"].get("PYTHONHASHSEED", "0")
    env["VLLM_USE_V1"] = config["environment"].get("VLLM_USE_V1", "0")
    env.pop("SimpleHYBRID_Disable_Single_Time_Decay", None)
    env.pop("SimpleHYBRID_Disable_HIT_EFFICIENCY", None)

    print(f"[run 4/4] Running: {' '.join(command)}", file=sys.stderr)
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
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(
                {"raw_summary": summary, "normalized": normalized_metrics(summary, config)},
                handle,
                indent=2,
            )
        break

    with open(run_dir / "exit_code.txt", "w", encoding="utf-8") as handle:
        handle.write(str(return_code))
    update_run_index(run_dir, test_name, metadata, return_code)
    return return_code


def main():
    return run_test(CONFIG_PATH, RESULTS_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
