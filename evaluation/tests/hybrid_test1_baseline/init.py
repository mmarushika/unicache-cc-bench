#!/usr/bin/env python3
"""Validate or prepare the hybrid_test1_baseline test inputs."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: python -m pip install PyYAML") from exc


TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[2]
CONFIG_PATH = TEST_DIR / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Test config must be a YAML mapping")
    return config


def resolve_repo_path(repo_root, value):
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def model_files_are_available(model_path):
    if not model_path.is_dir():
        return False, "model directory missing"

    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        try:
            index_data = json.loads(index.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            missing = [
                name for name in shard_names
                if not (model_path / name).is_file()
            ]
            if missing:
                return False, "missing weight shards: " + ", ".join(missing)
            return True, "all indexed weight shards found"
        except (json.JSONDecodeError, OSError) as exc:
            return False, f"invalid model weight index: {exc}"

    weight_files = list(model_path.glob("*.safetensors"))
    weight_files += list(model_path.glob("*.bin"))
    if weight_files:
        return True, "local weight file found"

    return False, "no model weight files or weight index found"


def validate_config(
        config,
        repo_root=REPO_ROOT,
        require_session_data=True,
        require_model_weights=False,
):
    errors = []
    simulator = config.get("simulator", {})
    model = config.get("model", {})
    tokenizer = config.get("tokenizer", {})
    tasks = config.get("tasks", [])

    for key in ("name", "description", "model", "tokenizer", "simulator",
                "environment", "tasks"):
        if key not in config:
            errors.append(f"Missing required config key: {key}")

    if simulator.get("block_size") != 16:
        errors.append("simulator.block_size must be explicitly set to 16")
    if simulator.get("eviction_policy") != "SimpleHYBRID":
        errors.append("simulator.eviction_policy must be SimpleHYBRID")
    if simulator.get("model") != model.get("path"):
        errors.append("simulator.model must match model.path")
    if model.get("id") != tokenizer.get("id"):
        errors.append("model.id must match tokenizer.id")
    for key in ("num_gpu_blocks", "num_cpu_blocks", "max_num_seqs",
                "max_model_len"):
        value = simulator.get(key)
        if not isinstance(value, int) or value <= 0:
            errors.append(f"simulator.{key} must be a positive integer")
    if not isinstance(simulator.get("tpot"), (int, float)) or simulator["tpot"] < 0:
        errors.append("simulator.tpot must be a non-negative number")
    if not isinstance(tasks, list) or len(tasks) != 6:
        errors.append("A baseline test1 config must contain exactly six tasks")

    model_path = resolve_repo_path(repo_root, model.get("path", ""))
    tokenizer_path = resolve_repo_path(repo_root, tokenizer.get("path", ""))
    if not model_path.is_dir():
        errors.append(f"Model directory missing: {model_path}")
    if not tokenizer_path.is_dir():
        errors.append(f"Tokenizer directory missing: {tokenizer_path}")
    if model_path.is_dir():
        if not (model_path / "config.json").is_file():
            errors.append(f"Model config missing: {model_path / 'config.json'}")
        if require_model_weights:
            weights_available, weight_error = model_files_are_available(model_path)
            if not weights_available:
                errors.append(f"Model weights unavailable: {weight_error}")
    if tokenizer_path.is_dir():
        if not (tokenizer_path / "tokenizer_config.json").is_file():
            errors.append(
                f"Tokenizer config missing: "
                f"{tokenizer_path / 'tokenizer_config.json'}"
            )

    task_ids = set()
    for task in tasks:
        name = task.get("name", "<unnamed>")
        task_id = task.get("task_id")
        if task_id in task_ids:
            errors.append(f"Duplicate task_id: {task_id}")
        task_ids.add(task_id)
        max_record = task.get("max_record")
        if not isinstance(max_record, int) or max_record <= 0:
            errors.append(f"{name}: max_record must be a positive integer")

        data_path = resolve_repo_path(repo_root, task.get("data_path", ""))
        if require_session_data and not data_path.is_file():
            raw_preparation = task.get("raw_preparation")
            preparation = task.get("preparation")
            raw_path = None
            if raw_preparation:
                raw_path = resolve_repo_path(
                    repo_root, raw_preparation.get("raw_path", "")
                )
            if preparation:
                missing_stages = []
                for stage in preparation:
                    stage_outputs = [
                        resolve_repo_path(repo_root, output)
                        for output in stage.get(
                            "outputs",
                            ([stage["output"]] if stage.get("output") else []),
                        )
                    ]
                    if stage_outputs and all(
                            output.is_file() for output in stage_outputs):
                        continue
                    missing_inputs = []
                    for item in stage.get(
                            "inputs", stage.get("raw_inputs", [])):
                        input_path = resolve_repo_path(repo_root, item)
                        if not input_path.is_file():
                            missing_inputs.append(str(input_path))
                    if missing_inputs:
                        missing_stages.append(
                            f"{stage.get('name', 'unnamed')}: missing "
                            + ", ".join(missing_inputs)
                        )
                if missing_stages:
                    errors.append(
                        f"{name}: prepared data unavailable: "
                        + "; ".join(missing_stages)
                    )
                else:
                    errors.append(
                        f"{name}: prepared session data missing; "
                        f"run init.py --prepare-missing"
                    )
            elif raw_path and raw_path.is_file():
                errors.append(
                    f"{name}: prepared session data missing; "
                    f"raw input is available at {raw_path}"
                )
            elif raw_preparation:
                errors.append(
                    f"{name}: prepared session data and required raw input "
                    f"are missing ({raw_path})"
                )
            else:
                errors.append(
                    f"{name}: prepared session data missing and no "
                    f"preparation command is configured: {data_path}"
                )
        elif require_session_data and data_path.is_file():
            manifest_status = read_manifest_status(
                task, data_path, repo_root, tokenizer.get("id")
            )
            if manifest_status["status"] != "valid":
                errors.append(
                    f"{name}: session provenance manifest is "
                    f"{manifest_status['status']} "
                    f"({manifest_status.get('manifest', '')})"
                )

    return errors


def inspect_session_file(path):
    """Return basic validation for a JSONL session file."""
    if not path.is_file():
        return {"valid": False, "error": "file missing"}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            line = handle.readline()
        if not line:
            return {"valid": False, "error": "file is empty"}
        record = json.loads(line)
        if not isinstance(record, dict):
            return {"valid": False, "error": "first record is not an object"}
        session = next(iter(record.values()), None)
        if not isinstance(session, dict) or "num_turns" not in session:
            return {"valid": False, "error": "missing num_turns session record"}
        turn = session.get("turn_1")
        if not isinstance(turn, dict):
            return {"valid": False, "error": "missing turn_1 session record"}
        if not isinstance(turn.get("input_text"), str):
            return {"valid": False, "error": "missing turn_1.input_text"}
        if not isinstance(turn.get("response_ids"), list):
            return {"valid": False, "error": "missing turn_1.response_ids"}
        return {"valid": True, "error": None}
    except (json.JSONDecodeError, OSError) as exc:
        return {"valid": False, "error": str(exc)}


def manifest_path(session_path):
    return session_path.with_name(session_path.name + ".manifest.json")


def build_session_manifest(task, session_path, repo_root, tokenizer_id=None):
    manifest = {
        "task": task["name"],
        "session_data": str(session_path),
        "session_data_sha256": sha256_file(session_path),
        "session_data_bytes": session_path.stat().st_size,
        "tokenizer": {
            "id": tokenizer_id or "Llama-3.1-8B-Instruct",
            "path": str(repo_root / "models/Llama-3.1-8B-Instruct"),
        },
    }
    preparation = task.get("raw_preparation")
    if preparation:
        raw_path = resolve_repo_path(repo_root, preparation["raw_path"])
        if raw_path.is_file():
            manifest["raw_input"] = str(raw_path)
            manifest["raw_input_sha256"] = sha256_file(raw_path)
            manifest["raw_input_bytes"] = raw_path.stat().st_size
        script_paths = [
            repo_root / "prepare_session_data.py",
            repo_root / "vllm/simulator/data_parser.py",
            repo_root / "models/Llama-3.1-8B-Instruct/tokenizer.json",
            repo_root / "models/Llama-3.1-8B-Instruct/tokenizer_config.json",
        ]
        manifest["preparation_scripts"] = {
            str(path): sha256_file(path) for path in script_paths
            if path.is_file()
        }
        prepare_script = repo_root / "prepare_session_data.py"
        if prepare_script.is_file():
            manifest["preparation_params"] = {
                "raw_path": manifest.get("raw_input"),
                "save_path": str(session_path),
                "tokenizer_id": tokenizer_id or "Llama-3.1-8B-Instruct",
            }
    return manifest


def write_session_manifest(task, session_path, repo_root, tokenizer_id=None):
    manifest = build_session_manifest(
        task, session_path, repo_root, tokenizer_id
    )
    path = manifest_path(session_path)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest_status(task, session_path, repo_root, tokenizer_id=None):
    path = manifest_path(session_path)
    if not path.is_file():
        return {"status": "missing", "manifest": str(path)}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "invalid", "error": str(exc), "manifest": str(path)}

    expected = build_session_manifest(
        task, session_path, repo_root, tokenizer_id
    )
    # Hashing here is intentional and makes stale session-data manifests detectable.
    mismatches = []
    for key in ("session_data_sha256", "raw_input_sha256"):
        if key in expected and manifest.get(key) != expected[key]:
            mismatches.append(key)
    for key in ("preparation_scripts",):
        if key in expected and manifest.get(key) != expected[key]:
            mismatches.append(key)
    if mismatches:
        return {
            "status": "stale",
            "manifest": str(path),
            "mismatches": mismatches,
        }
    return {"status": "valid", "manifest": str(path)}


def prepare_missing(config, repo_root=REPO_ROOT, dry_run=False):
    actions = []
    tasks = config["tasks"]
    for task_index, task in enumerate(tasks, start=1):
        print(
            f"[{task_index}/{len(tasks)}] Checking {task['name']}",
            file=sys.stderr,
        )
        data_path = resolve_repo_path(repo_root, task["data_path"])
        if data_path.is_file():
            print(
                f"[{task_index}/{len(tasks)}] {task['name']}: output exists",
                file=sys.stderr,
            )
            continue

        preparation = task.get("preparation") or task.get("raw_preparation")
        if not preparation:
            actions.append({
                "task": task["name"],
                "action": "missing",
                "error": f"No preparation command configured for {data_path}",
            })
            continue

        stages = preparation if isinstance(preparation, list) else (
            [{
                "name": "prepare",
                "output": str(data_path),
                "raw_inputs": (
                    [preparation["raw_path"]] if preparation.get("raw_path")
                    else []
                ),
                "command": preparation["command"],
            }]
        )

        for stage_index, stage in enumerate(stages, start=1):
            print(
                f"[{task_index}/{len(tasks)}] "
                f"Stage {stage_index}/{len(stages)}: "
                f"{stage.get('name', 'unnamed')}",
                file=sys.stderr,
            )
            stage_outputs = [
                resolve_repo_path(repo_root, output)
                for output in stage.get("outputs",
                                        ([stage["output"]] if stage.get("output")
                                         else []))
            ]
            if stage_outputs and all(output.is_file() for output in stage_outputs):
                continue

            missing_inputs = [
                resolve_repo_path(repo_root, item)
                for item in stage.get("inputs", stage.get("raw_inputs", []))
                if not resolve_repo_path(repo_root, item).is_file()
                and not stage.get("allow_missing_inputs", False)
            ]
            if missing_inputs:
                actions.append({
                    "task": task["name"],
                    "action": "missing",
                    "error": (
                        f"Stage '{stage.get('name', 'unnamed')}' requires missing "
                        f"input(s): " + ", ".join(str(path) for path in missing_inputs)
                    ),
                })
                continue

            replacements = {
                "{python}": sys.executable,
                "{repo_root}": str(repo_root),
                "{tokenizer}": str(
                    resolve_repo_path(repo_root,
                                      config["tokenizer"]["path"])
                ),
            }
            command = []
            for part in stage["command"]:
                rendered = str(part)
                for placeholder, replacement in replacements.items():
                    rendered = rendered.replace(placeholder, replacement)
                command.append(rendered)

            actions.append({
                "task": task["name"],
                "stage": stage.get("name", "unnamed"),
                "action": "prepare",
                "command": command,
            })
            if dry_run:
                continue

            for output in stage_outputs:
                output.parent.mkdir(parents=True, exist_ok=True)
            cwd = resolve_repo_path(
                repo_root, stage.get("cwd", ".")
            )
            cwd.mkdir(parents=True, exist_ok=True)
            print(
                f"[prepare] {task['name']} / "
                f"{stage.get('name', 'unnamed')}: {' '.join(command)}",
                file=sys.stderr,
            )
            subprocess.run(command, cwd=cwd, check=True)

        if data_path.is_file() and not dry_run:
            write_session_manifest(
                task,
                data_path,
                repo_root,
                config["tokenizer"]["id"],
            )

    return actions


def main():
    parser = argparse.ArgumentParser(
        description="Validate or prepare the hybrid test1 baseline inputs")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--write-manifests",
        action="store_true",
        help="Write provenance manifests next to existing prepared session files",
    )
    args = parser.parse_args()

    repo_root = REPO_ROOT
    config = load_config(args.config)
    errors = validate_config(
        config,
        repo_root,
        require_model_weights=False,
    )
    actions = []

    if args.prepare_missing and not args.dry_run:
        print("[prepare] Starting dependency-aware preparation", file=sys.stderr)
        actions = prepare_missing(config, repo_root, dry_run=False)
        print("[prepare] Preparation complete", file=sys.stderr)
        after_errors = validate_config(
            config,
            repo_root,
            require_model_weights=False,
        )
        errors = after_errors
    elif args.prepare_missing or args.dry_run:
        actions = prepare_missing(config, repo_root, dry_run=True)

    session_status = {}
    manifest_status = {}
    for task_index, task in enumerate(config["tasks"], start=1):
        print(
            f"[validate {task_index}/{len(config['tasks'])}] {task['name']}",
            file=sys.stderr,
        )
        path = resolve_repo_path(repo_root, task["data_path"])
        session_status[task["name"]] = inspect_session_file(path)
        if args.write_manifests and path.is_file():
            write_session_manifest(
                task, path, repo_root, config["tokenizer"]["id"]
            )
        if path.is_file():
            manifest_status[task["name"]] = read_manifest_status(
                task, path, repo_root, config["tokenizer"]["id"]
            )
        else:
            manifest_status[task["name"]] = {
                "status": "not_created",
                "manifest": str(manifest_path(path)),
            }

    result = {
        "valid": not errors,
        "errors": errors,
        "actions": actions,
        "sessions": session_status,
        "manifests": manifest_status,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if result["valid"]:
            print("Baseline setup is valid.")
        else:
            print("Baseline setup validation failed:")
            for error in errors:
                print(f"  - {error}")
        for action in actions:
            print(f"  - {action['task']}: {action['action']}")
            if action.get("command"):
                print("    " + " ".join(action["command"]))
            if action.get("error"):
                print("    " + action["error"])

    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
