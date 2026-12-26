#!/usr/bin/env python3
"""Validate or prepare the hybrid_test1_cc_bench evaluation test inputs."""

import argparse
import importlib.util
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
BASELINE_DIR = TEST_DIR.parent / "hybrid_test1_baseline"

_spec = importlib.util.spec_from_file_location("_baseline_init", BASELINE_DIR / "init.py")
assert _spec is not None and _spec.loader is not None
_baseline_init = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baseline_init)

inspect_session_file = _baseline_init.inspect_session_file
load_config = _baseline_init.load_config
resolve_repo_path = _baseline_init.resolve_repo_path
sha256_file = _baseline_init.sha256_file
write_session_manifest = _baseline_init.write_session_manifest
read_manifest_status = _baseline_init.read_manifest_status


def validate_cc_bench_sidecar(task, repo_root, max_model_len):
    """Validate timing sidecar existence, checksum, and per-turn alignment."""
    sidecar_rel = task.get("timing_sidecar")
    if not sidecar_rel:
        return []
    sidecar_path = resolve_repo_path(repo_root, sidecar_rel)
    data_path = resolve_repo_path(repo_root, task["data_path"])
    if not sidecar_path.is_file():
        return [f"{task['name']}: timing_sidecar missing: {sidecar_path}"]
    if not data_path.is_file():
        return [f"{task['name']}: session data missing: {data_path}"]
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return [f"{task['name']}: invalid timing_sidecar JSON: {exc}"]
    expected_sha = sidecar.get("session_data_sha256")
    if not expected_sha:
        return [f"{task['name']}: timing_sidecar missing session_data_sha256"]
    actual_sha = sha256_file(data_path)
    if expected_sha != actual_sha:
        return [
            f"{task['name']}: timing_sidecar session_data_sha256 mismatch "
            f"({expected_sha} != {actual_sha})"
        ]

    errors = []
    sc_sessions = sidecar.get("sessions", {})
    seen_sids = set()
    with open(data_path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            sid, rec = next(iter(json.loads(line).items()))
            seen_sids.add(sid)
            if not sid.startswith("alfred_") or "_turn_" in sid:
                errors.append(f"{task['name']}: bad session ID {sid!r} (line {line_no})")
                break
            nt = int(rec["num_turns"])
            if sid not in sc_sessions:
                errors.append(f"{task['name']}: sidecar missing session {sid!r}")
                break
            sc = sc_sessions[sid]
            gaps = sc.get("gaps_seconds", {})
            if "1" in gaps:
                errors.append(f"{task['name']}: turn_1 has gap in {sid!r}")
                break
            if set(gaps.keys()) != {str(k) for k in range(2, nt + 1)}:
                errors.append(f"{task['name']}: gap key mismatch in {sid!r}")
                break
            for k in range(1, nt + 1):
                td = rec[f"turn_{k}"]
                if len(td["input_ids"]) + len(td["response_ids"]) > max_model_len:
                    errors.append(
                        f"{task['name']}: {sid} turn_{k} exceeds max_model_len={max_model_len}"
                    )
                    break
    extra = set(sc_sessions.keys()) - seen_sids
    if extra:
        errors.append(f"{task['name']}: sidecar has {len(extra)} extra sessions")
    return errors


def validate_config(config, repo_root=REPO_ROOT, require_session_data=True):
    errors = []
    simulator = config.get("simulator", {})
    model = config.get("model", {})
    tokenizer = config.get("tokenizer", {})
    tasks = config.get("tasks", [])
    if len(tasks) != 6:
        errors.append("hybrid_test1_cc_bench must contain exactly 6 tasks")
    if simulator.get("block_size") != 16:
        errors.append("simulator.block_size must be 16")
    if simulator.get("eviction_policy") != "SimpleHYBRID":
        errors.append("simulator.eviction_policy must be SimpleHYBRID")

    max_model_len = simulator.get("max_model_len", 131072)
    for task in tasks:
        name = task.get("name", "<unnamed>")
        data_path = resolve_repo_path(repo_root, task.get("data_path", ""))
        if require_session_data:
            if not data_path.is_file():
                errors.append(f"{name}: missing session data {data_path}")
            else:
                info = inspect_session_file(data_path)
                if not info["valid"]:
                    errors.append(f"{name}: invalid session data: {info['error']}")
                if task.get("timing_sidecar"):
                    errors.extend(validate_cc_bench_sidecar(task, repo_root, max_model_len))
                else:
                    mstatus = read_manifest_status(task, data_path, repo_root, tokenizer.get("id"))
                    if mstatus["status"] == "stale":
                        errors.append(f"{name}: stale manifest")
    return errors


def prepare_missing(config, repo_root=REPO_ROOT, dry_run=False):
    actions = []
    for task in config["tasks"]:
        data_path = resolve_repo_path(repo_root, task["data_path"])
        sidecar_rel = task.get("timing_sidecar")
        sidecar_path = resolve_repo_path(repo_root, sidecar_rel) if sidecar_rel else None
        needs_sidecar = False
        if sidecar_path and sidecar_path.is_file() and data_path.is_file():
            sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sc.get("session_data_sha256") != sha256_file(data_path):
                needs_sidecar = True
        elif sidecar_path and not sidecar_path.is_file():
            needs_sidecar = True

        if data_path.is_file() and not needs_sidecar:
            continue

        stages = task.get("preparation", [])
        for stage in stages:
            stage_outputs = [resolve_repo_path(repo_root, out) for out in stage.get("outputs", [])]
            if stage_outputs and all(p.is_file() for p in stage_outputs) and not (
                stage.get("name") == "finalize-tokenized-and-sidecar" and needs_sidecar
            ):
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
            actions.append({"task": task["name"], "stage": stage.get("name"), "command": command})
            if not dry_run:
                for out in stage_outputs:
                    out.parent.mkdir(parents=True, exist_ok=True)
                cwd = resolve_repo_path(repo_root, stage.get("cwd", "."))
                print(f"[prepare] {task['name']} / {stage.get('name')}: {' '.join(command)}", file=sys.stderr)
                subprocess.run(command, cwd=cwd, check=True)
        if data_path.is_file() and not dry_run:
            write_session_manifest(task, data_path, repo_root, config["tokenizer"]["id"])
    return actions


def main():
    parser = argparse.ArgumentParser(description="Validate or prepare hybrid_test1_cc_bench")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    actions = prepare_missing(config, REPO_ROOT, dry_run=args.dry_run) if (args.prepare_missing or args.dry_run) else []
    errors = validate_config(config, REPO_ROOT, require_session_data=not args.dry_run)
    result = {"valid": not errors, "errors": errors, "actions": actions}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Setup is valid." if result["valid"] else "Validation failed:\n" + "\n".join(errors))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
