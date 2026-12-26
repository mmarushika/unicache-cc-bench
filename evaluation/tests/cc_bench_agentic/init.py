#!/usr/bin/env python3
"""Validate or prepare a CC-Bench agentic evaluation test."""

import argparse
import hashlib
import json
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


def manifest_path(session_path):
    return session_path.with_name(session_path.name + ".manifest.json")


def inspect_session_file(path, max_model_len=None):
    """Validate CC-Bench JSONL session file schema, agentic prefix, and length."""
    if not path.is_file():
        return {"valid": False, "error": "file missing"}
    sessions = 0
    turns = 0
    max_input_tokens = 0
    non_agentic_ids = []
    oversized = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict) or len(record) != 1:
                    return {
                        "valid": False,
                        "error": f"line {line_no}: expected single-key session dict",
                    }
                sid, session = next(iter(record.items()))
                if not isinstance(session, dict) or session.get("id") != sid:
                    return {
                        "valid": False,
                        "error": f"line {line_no}: outer key does not match inner id",
                    }
                if not sid.startswith("alfred_") or "_turn_" in sid:
                    non_agentic_ids.append(sid)
                num_turns = session.get("num_turns")
                if not isinstance(num_turns, int) or num_turns < 1:
                    return {
                        "valid": False,
                        "error": f"line {line_no}: invalid num_turns={num_turns!r}",
                    }
                for t in range(1, num_turns + 1):
                    turn = session.get(f"turn_{t}")
                    if not isinstance(turn, dict):
                        return {
                            "valid": False,
                            "error": f"line {line_no}: missing turn_{t}",
                        }
                    if not isinstance(turn.get("input_text"), str):
                        return {
                            "valid": False,
                            "error": f"line {line_no}: missing turn_{t}.input_text",
                        }
                    if not isinstance(turn.get("input_ids"), list):
                        return {
                            "valid": False,
                            "error": f"line {line_no}: missing turn_{t}.input_ids",
                        }
                    if not isinstance(turn.get("response_ids"), list):
                        return {
                            "valid": False,
                            "error": f"line {line_no}: missing turn_{t}.response_ids",
                        }
                    in_len = len(turn["input_ids"])
                    if in_len > max_input_tokens:
                        max_input_tokens = in_len
                    if max_model_len is not None and in_len > max_model_len:
                        oversized.append((sid, t, in_len))
                sessions += 1
                turns += num_turns
        if sessions == 0:
            return {"valid": False, "error": "file is empty"}
        if non_agentic_ids:
            return {
                "valid": False,
                "error": f"non-agentic or malformed session IDs: {non_agentic_ids[:3]}",
            }
        if oversized:
            return {
                "valid": False,
                "error": f"turns exceed max_model_len={max_model_len}: {oversized[:3]}",
            }
        return {
            "valid": True,
            "error": None,
            "sessions": sessions,
            "turns": turns,
            "max_input_tokens": max_input_tokens,
        }
    except (json.JSONDecodeError, OSError) as exc:
        return {"valid": False, "error": str(exc)}


def _raw_json_for_task(task, repo_root):
    for stage in task.get("preparation", []):
        if stage.get("name") == "prepare-cc-bench-json":
            outs = stage.get("outputs", [])
            if outs:
                return resolve_repo_path(repo_root, outs[0])
    return None


def build_session_manifest(task, session_path, repo_root, tokenizer_id=None, max_model_len=None):
    inspection = inspect_session_file(session_path, max_model_len=max_model_len)
    manifest = {
        "task": task["name"],
        "session_data": str(session_path),
        "session_data_sha256": sha256_file(session_path),
        "session_data_bytes": session_path.stat().st_size,
        "sessions": inspection.get("sessions"),
        "turns": inspection.get("turns"),
        "max_input_tokens": inspection.get("max_input_tokens"),
        "tokenizer": {
            "id": tokenizer_id or "Llama-3.1-8B-Instruct",
            "path": str(repo_root / "models/Llama-3.1-8B-Instruct"),
        },
    }
    raw_path = _raw_json_for_task(task, repo_root)
    if raw_path and raw_path.is_file():
        manifest["raw_input"] = str(raw_path)
        manifest["raw_input_sha256"] = sha256_file(raw_path)
        manifest["raw_input_bytes"] = raw_path.stat().st_size
    script_paths = [
        repo_root / "TaskData/CC-Bench/prepare_cc_bench_data.py",
        repo_root / "prepare_session_data.py",
        repo_root / "vllm/simulator/data_parser.py",
        repo_root / "models/Llama-3.1-8B-Instruct/tokenizer.json",
        repo_root / "models/Llama-3.1-8B-Instruct/tokenizer_config.json",
    ]
    manifest["preparation_scripts"] = {
        str(p): sha256_file(p) for p in script_paths if p.is_file()
    }
    return manifest


def write_session_manifest(task, session_path, repo_root, tokenizer_id=None, max_model_len=None):
    manifest = build_session_manifest(
        task, session_path, repo_root, tokenizer_id, max_model_len
    )
    path = manifest_path(session_path)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest_status(task, session_path, repo_root, tokenizer_id=None, max_model_len=None):
    path = manifest_path(session_path)
    if not path.is_file():
        return {"status": "missing", "manifest": str(path)}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "invalid", "error": str(exc), "manifest": str(path)}
    expected = build_session_manifest(
        task, session_path, repo_root, tokenizer_id, max_model_len
    )
    mismatches = [
        key
        for key in ("session_data_sha256", "raw_input_sha256", "preparation_scripts")
        if key in expected and manifest.get(key) != expected[key]
    ]
    if mismatches:
        return {"status": "stale", "manifest": str(path), "mismatches": mismatches}
    return {"status": "valid", "manifest": str(path)}


def validate_config(config, repo_root=REPO_ROOT, require_session_data=True):
    errors = []
    simulator = config.get("simulator", {})
    model = config.get("model", {})
    tokenizer = config.get("tokenizer", {})
    tasks = config.get("tasks", [])

    for key in ("name", "description", "model", "tokenizer", "simulator", "environment", "tasks"):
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
    for key in ("num_gpu_blocks", "num_cpu_blocks", "max_num_seqs", "max_model_len"):
        val = simulator.get(key)
        if not isinstance(val, int) or val <= 0:
            errors.append(f"simulator.{key} must be a positive integer")
    if not isinstance(simulator.get("tpot"), (int, float)) or simulator["tpot"] < 0:
        errors.append("simulator.tpot must be a non-negative number")
    if not isinstance(tasks, list) or len(tasks) != 1:
        errors.append("A cc_bench_agentic config must contain exactly one agentic task")

    model_path = resolve_repo_path(repo_root, model.get("path", ""))
    tok_path = resolve_repo_path(repo_root, tokenizer.get("path", ""))
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        errors.append(f"Model config missing: {model_path / 'config.json'}")
    if not tok_path.is_dir() or not (tok_path / "tokenizer_config.json").is_file():
        errors.append(f"Tokenizer config missing: {tok_path / 'tokenizer_config.json'}")

    max_model_len = simulator.get("max_model_len")
    for task in tasks:
        name = task.get("name", "<unnamed>")
        if not isinstance(task.get("max_record"), int) or task["max_record"] <= 0:
            errors.append(f"{name}: max_record must be a positive integer")
        data_path = resolve_repo_path(repo_root, task.get("data_path", ""))
        if require_session_data:
            if not data_path.is_file():
                errors.append(
                    f"{name}: prepared session data missing; run init.py --prepare-missing"
                )
            else:
                info = inspect_session_file(data_path, max_model_len=max_model_len)
                if not info["valid"]:
                    errors.append(f"{name}: invalid session data: {info['error']}")
                else:
                    mstatus = read_manifest_status(
                        task, data_path, repo_root, tokenizer.get("id"), max_model_len
                    )
                    if mstatus["status"] != "valid":
                        errors.append(
                            f"{name}: session provenance manifest is {mstatus['status']} "
                            f"({mstatus.get('manifest', '')})"
                        )
    return errors


def prepare_missing(config, repo_root=REPO_ROOT, dry_run=False):
    actions = []
    max_model_len = config.get("simulator", {}).get("max_model_len")
    for task_index, task in enumerate(config["tasks"], start=1):
        print(f"[{task_index}/{len(config['tasks'])}] Checking {task['name']}", file=sys.stderr)
        data_path = resolve_repo_path(repo_root, task["data_path"])
        if data_path.is_file():
            print(f"[{task_index}/{len(config['tasks'])}] {task['name']}: output exists", file=sys.stderr)
            continue
        stages = task.get("preparation", [])
        if not stages:
            actions.append({"task": task["name"], "action": "missing", "error": f"No preparation for {data_path}"})
            continue
        for stage_index, stage in enumerate(stages, start=1):
            stage_outputs = [resolve_repo_path(repo_root, out) for out in stage.get("outputs", [])]
            if stage_outputs and all(p.is_file() for p in stage_outputs):
                continue
            replacements = {
                "{python}": sys.executable,
                "{repo_root}": str(repo_root),
                "{tokenizer}": str(resolve_repo_path(repo_root, config["tokenizer"]["path"])),
            }
            command = []
            for part in stage["command"]:
                rendered = str(part)
                for ph, val in replacements.items():
                    rendered = rendered.replace(ph, val)
                command.append(rendered)
            actions.append({"task": task["name"], "stage": stage.get("name"), "action": "prepare", "command": command})
            if dry_run:
                continue
            for out in stage_outputs:
                out.parent.mkdir(parents=True, exist_ok=True)
            cwd = resolve_repo_path(repo_root, stage.get("cwd", "."))
            print(f"[prepare {stage_index}/{len(stages)}] {stage.get('name')}: {' '.join(command)}", file=sys.stderr)
            subprocess.run(command, cwd=cwd, check=True)
        if data_path.is_file() and not dry_run:
            write_session_manifest(
                task, data_path, repo_root, config["tokenizer"]["id"], max_model_len
            )
    return actions


def main(default_config_path=CONFIG_PATH):
    parser = argparse.ArgumentParser(description="Validate or prepare CC-Bench agentic evaluation inputs")
    parser.add_argument("--config", type=Path, default=default_config_path)
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-manifests", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    actions = []
    if args.prepare_missing and not args.dry_run:
        actions = prepare_missing(config, REPO_ROOT, dry_run=False)
    elif args.prepare_missing or args.dry_run:
        actions = prepare_missing(config, REPO_ROOT, dry_run=True)

    max_model_len = config.get("simulator", {}).get("max_model_len")
    sessions = {}
    manifests = {}
    for task in config["tasks"]:
        path = resolve_repo_path(REPO_ROOT, task["data_path"])
        sessions[task["name"]] = inspect_session_file(path, max_model_len=max_model_len)
        if args.write_manifests and path.is_file():
            write_session_manifest(task, path, REPO_ROOT, config["tokenizer"]["id"], max_model_len)
        manifests[task["name"]] = (
            read_manifest_status(task, path, REPO_ROOT, config["tokenizer"]["id"], max_model_len)
            if path.is_file()
            else {"status": "not_created", "manifest": str(manifest_path(path))}
        )

    errors = validate_config(config, REPO_ROOT, require_session_data=not args.dry_run)
    result = {
        "valid": not errors,
        "errors": errors,
        "actions": actions,
        "sessions": sessions,
        "manifests": manifests,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Setup is valid." if result["valid"] else "Setup validation failed:")
        for err in errors:
            print(f"  - {err}")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
