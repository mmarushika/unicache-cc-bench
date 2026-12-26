# SPDX-License-Identifier: Apache-2.0
"""Convert CC-Bench trajectories into UniCache raw conversation JSON.

Produces the standard UniCache raw JSON array consumed by the unmodified
``prepare_session_data.py`` -> ``vllm/simulator/data_parser.py`` pipeline:

    [{"id": "alfred_ccbench_...", "conversations": [{"from": "user", "value": "..."},
                                                    {"from": "assistant", "value": "..."}]}]

Key design choices:
- **Timing disclaimer**: CC-Bench client-side JSONL timestamps are NOT
  emitted as verified LLM request-arrival timestamps. Output sessions are
  intended for UniCache's existing synthetic-timing simulation path
  (Poisson session arrivals + configured log-normal inter-turn gaps).
- **Agentic classification**: Session IDs default to the ``alfred_ccbench_``
  prefix so the unmodified ``SimpleHYBRID`` classifier in
  ``vllm/core/block/prefix_caching_block.py`` and
  ``vllm/simulator/output_simulator.py`` routes blocks to
  ``TaskType.MULTI_TURN_AGENTIC`` (``agentic`` queue) without code changes.
  IDs are validated to never contain ``_turn_`` (reserved by
  ``OutputSimulator.parser_conv_key``).
- **Task-level split**: When ``--task-split train|test`` is used, unique
  ``task_id`` values are split deterministically so all model variants of a
  task stay strictly in one partition.
- **Strict alternation**: ``prepare_session_data.py`` requires alternating
  ``user``/``assistant`` string turns. Consecutive same-role messages are
  merged with ``\\n\\n``, leading ``assistant`` messages before the first
  ``user`` are dropped, and a trailing unpaired ``user`` message is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_DATASET_NAME = "zai-org/CC-Bench-trajectories"
DEFAULT_SPLIT = "train"
DEFAULT_SESSION_ID_PREFIX = "alfred_ccbench_"
DEFAULT_TASK_ID_FIELD = "task_id"
DEFAULT_ROW_ID_FIELD = "id"
DEFAULT_TRAJECTORY_FIELD = "trajectory"
DEFAULT_MODEL_NAME_FIELD = "model_name"

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ConversionStats:
    """Accounting of input rows, events, filters, and emitted sessions."""

    total_rows: int = 0
    rows_after_model_filter: int = 0
    rows_after_task_split: int = 0
    invalid_trajectory_json: int = 0
    non_list_trajectory: int = 0
    non_dict_event: int = 0
    skipped_event_type: int = 0
    skipped_sidechain: int = 0
    skipped_meta: int = 0
    skipped_compact_summary: int = 0
    skipped_api_error: int = 0
    skipped_thinking_blocks: int = 0
    skipped_unknown_content_blocks: int = 0
    compaction_boundaries_seen: int = 0
    compact_summaries_seen: int = 0
    sessions_split_by_compaction: int = 0
    compaction_segments_emitted: int = 0
    excluded_sessions_negative_gap: int = 0
    excluded_sessions_missing_gap_ts: int = 0
    negative_gaps_found: int = 0
    zero_gaps_found: int = 0
    positive_gaps_found: int = 0
    missing_gap_timestamps: int = 0
    missing_or_invalid_session_id: int = 0
    empty_serialized_events: int = 0
    dropped_leading_assistant: int = 0
    dropped_trailing_user: int = 0
    merged_same_role_events: int = 0
    dropped_sessions_no_complete_turn: int = 0
    out_of_order_events_raw: int = 0
    rows_with_multiple_event_session_ids: int = 0
    emitted_sessions: int = 0
    emitted_turns: int = 0


def sanitize_id_token(value: Any) -> str:
    """Sanitize a session-ID fragment and prevent '_turn_' collisions."""
    token = _SAFE_ID_RE.sub("-", str(value).strip()).strip("-")
    token = token.replace("_turn_", "-turn-")
    return token or "unknown"


def _parse_iso_timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    iso = stripped[:-1] + "+00:00" if stripped.endswith("Z") else stripped
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.timestamp()


def _flatten_tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", "")).strip()
                if text:
                    parts.append(text)
            elif isinstance(item, str):
                text = item.strip()
                if text:
                    parts.append(text)
            else:
                parts.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def serialize_message_content(
    event: dict[str, Any],
    *,
    include_thinking: bool = False,
    stats: ConversionStats | None = None,
) -> str:
    """Deterministically serialize a Claude Code event message to text."""
    message = event.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            text = block.strip()
            if text:
                parts.append(text)
            continue
        if not isinstance(block, dict):
            if stats is not None:
                stats.skipped_unknown_content_blocks += 1
            continue

        btype = block.get("type")
        if btype == "text":
            text = str(block.get("text", "")).strip()
            if text:
                parts.append(text)
        elif btype == "tool_use":
            name = block.get("name", "unknown")
            call_id = block.get("id", "")
            tool_input = json.dumps(
                block.get("input", {}), ensure_ascii=False, sort_keys=True
            )
            header = (
                f"[tool_use name={name} id={call_id}]"
                if call_id
                else f"[tool_use name={name}]"
            )
            parts.append(f"{header}\n{tool_input}")
        elif btype == "tool_result":
            call_id = block.get("tool_use_id", "")
            is_error = bool(block.get("is_error", False))
            body = _flatten_tool_result_content(block.get("content"))
            header = (
                f"[tool_result tool_use_id={call_id} is_error={is_error}]"
                if call_id
                else f"[tool_result is_error={is_error}]"
            )
            parts.append(f"{header}\n{body}" if body else header)
        elif btype == "thinking":
            if include_thinking:
                thought = str(block.get("thinking", "")).strip()
                if thought:
                    parts.append(f"[thinking]\n{thought}")
            elif stats is not None:
                stats.skipped_thinking_blocks += 1
        else:
            if stats is not None:
                stats.skipped_unknown_content_blocks += 1

    return "\n\n".join(parts).strip()


def normalize_to_alternating_turns(
    messages: Sequence[tuple[str, str]],
    stats: ConversionStats | None = None,
) -> list[dict[str, str]]:
    """Merge consecutive same-role messages and trim to complete U/A pairs."""
    merged: list[dict[str, str]] = []
    for role, text in messages:
        if not text:
            continue
        if merged and merged[-1]["from"] == role:
            merged[-1]["value"] = f"{merged[-1]['value']}\n\n{text}"
            if stats is not None:
                stats.merged_same_role_events += 1
        else:
            merged.append({"from": role, "value": text})

    while merged and merged[0]["from"] != "user":
        merged.pop(0)
        if stats is not None:
            stats.dropped_leading_assistant += 1

    if len(merged) % 2 == 1:
        merged.pop()
        if stats is not None:
            stats.dropped_trailing_user += 1

    return merged


def split_task_ids(
    task_ids: Iterable[Any],
    *,
    train_fraction: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    """Deterministically split unique task IDs into train and test sets."""
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(
            f"train_fraction must be in (0, 1), got {train_fraction}."
        )
    ordered = sorted({str(tid) for tid in task_ids})
    if len(ordered) < 2:
        raise ValueError(
            f"Need at least 2 distinct task IDs to split, got {len(ordered)}."
        )
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_train = max(1, min(len(ordered) - 1, int(round(len(ordered) * train_fraction))))
    return set(ordered[:n_train]), set(ordered[n_train:])


def _validate_columns(
    column_names: Sequence[str],
    required: Sequence[str],
) -> None:
    available = set(column_names)
    missing = [col for col in required if col not in available]
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {missing}. "
            f"Available columns: {sorted(available)}"
        )


def _classify_event_kind(event: dict[str, Any]) -> str:
    """Classify a Claude Code event for diagnostic temporal metadata."""
    if event.get("isCompactSummary"):
        return "compact_summary"
    ev_type = event.get("type")
    content = (event.get("message") or {}).get("content")
    if ev_type == "user":
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for b in content
        ):
            return "tool_result"
        return "user_prompt"
    if ev_type == "assistant":
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_use"
            for b in content
        ):
            return "assistant_tool_use"
        return "assistant_text"
    return str(ev_type or "unknown")


def _extract_tool_ids(event: dict[str, Any]) -> tuple[list[str], bool]:
    """Return (tool_use/tool_result IDs, is_parallel_tool_use) for an event."""
    content = (event.get("message") or {}).get("content")
    if not isinstance(content, list):
        return [], False
    tu_ids = [
        str(b.get("id"))
        for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")
    ]
    tr_ids = [
        str(b.get("tool_use_id"))
        for b in content
        if isinstance(b, dict)
        and b.get("type") == "tool_result"
        and b.get("tool_use_id")
    ]
    if tu_ids:
        return tu_ids, len(tu_ids) > 1
    return tr_ids, len(tr_ids) > 1


def normalize_to_alternating_turns_with_events(
    events_with_roles: Sequence[tuple[int, float | None, str, str, dict[str, Any]]],
    stats: ConversionStats | None = None,
) -> tuple[list[dict[str, str]], list[list[tuple[int, float | None, str, str, dict[str, Any]]]]]:
    """Merge consecutive same-role events and trim to complete U/A pairs, keeping event groups."""
    merged: list[dict[str, str]] = []
    groups: list[list[tuple[int, float | None, str, str, dict[str, Any]]]] = []
    for item in events_with_roles:
        _, _, role, text, _ = item
        if not text:
            continue
        if merged and merged[-1]["from"] == role:
            merged[-1]["value"] = f"{merged[-1]['value']}\n\n{text}"
            groups[-1].append(item)
            if stats is not None:
                stats.merged_same_role_events += 1
        else:
            merged.append({"from": role, "value": text})
            groups.append([item])

    while merged and merged[0]["from"] != "user":
        merged.pop(0)
        groups.pop(0)
        if stats is not None:
            stats.dropped_leading_assistant += 1

    if len(merged) % 2 == 1:
        merged.pop()
        groups.pop()
        if stats is not None:
            stats.dropped_trailing_user += 1

    return merged, groups


def _reconstruct_dag_segments(
    events: Sequence[Any],
    *,
    compaction_mode: str,
) -> list[tuple[str, dict[str, Any] | None, list[tuple[int, dict[str, Any]]]]]:
    """Reconstruct main-chain segments via parentUuid DAG when uuids exist, else list order."""
    indexed_dicts: list[tuple[int, dict[str, Any]]] = [
        (idx, ev) for idx, ev in enumerate(events) if isinstance(ev, dict)
    ]
    has_uuids = any(ev.get("uuid") is not None for _, ev in indexed_dicts)
    if not has_uuids:
        # Fallback for synthetic/minimal fixtures without uuid/parentUuid.
        segs: list[tuple[str, dict[str, Any] | None, list[tuple[int, dict[str, Any]]]]] = [
            ("initial", None, [])
        ]
        for idx, ev in indexed_dicts:
            ev_type = ev.get("type")
            if ev_type == "system" and ev.get("subtype") == "compact_boundary":
                if compaction_mode == "split":
                    if segs[-1][2]:
                        segs.append(("compact_boundary", ev, [(idx, ev)]))
                    else:
                        segs[-1] = ("compact_boundary", ev, segs[-1][2] + [(idx, ev)])
                else:
                    segs[-1][2].append((idx, ev))
                continue
            if compaction_mode == "split" and bool(ev.get("isCompactSummary", False)):
                prev_was_cb = (
                    idx > 0
                    and isinstance(events[idx - 1], dict)
                    and events[idx - 1].get("type") == "system"
                    and events[idx - 1].get("subtype") == "compact_boundary"
                )
                if not prev_was_cb and segs[-1][2]:
                    segs.append(("isCompactSummary_without_boundary", ev, []))
            segs[-1][2].append((idx, ev))
        return [s for s in segs if s[2]]

    children: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    roots: list[tuple[int, dict[str, Any]]] = []
    for idx, ev in indexed_dicts:
        if ev.get("type") == "summary" or bool(ev.get("isSidechain", False)):
            continue
        parent_uuid = ev.get("parentUuid")
        if parent_uuid is None:
            roots.append((idx, ev))
        else:
            children.setdefault(str(parent_uuid), []).append((idx, ev))

    if not roots:
        return []

    reconstructed: list[
        tuple[str, dict[str, Any] | None, list[tuple[int, dict[str, Any]]]]
    ] = []
    for ridx, rev in sorted(roots, key=lambda x: x[0]):
        parent_map: dict[int, int | None] = {ridx: None}
        depth_map: dict[int, int] = {ridx: 1}
        stack: list[tuple[int, dict[str, Any]]] = [(ridx, rev)]
        best_node = ridx
        while stack:
            ci, ce = stack.pop()
            cu = ce.get("uuid")
            kids = children.get(str(cu), []) if cu is not None else []
            if compaction_mode == "split":
                kids = [
                    (ki, ke)
                    for ki, ke in kids
                    if not (
                        ke.get("type") == "system"
                        and ke.get("subtype") == "compact_boundary"
                    )
                ]
            if not kids:
                if (depth_map[ci], ci) > (depth_map[best_node], best_node):
                    best_node = ci
            else:
                for ki, ke in kids:
                    if ki not in parent_map:
                        parent_map[ki] = ci
                        depth_map[ki] = depth_map[ci] + 1
                        stack.append((ki, ke))

        chain: list[tuple[int, dict[str, Any]]] = []
        cur: int | None = best_node
        while cur is not None:
            chain.append((cur, events[cur]))
            cur = parent_map[cur]
        chain.reverse()

        if rev.get("type") == "system" and rev.get("subtype") == "compact_boundary":
            btype = "compact_boundary"
            brev: dict[str, Any] | None = rev
        elif bool(rev.get("isCompactSummary", False)):
            btype = "isCompactSummary_without_boundary"
            brev = rev
        else:
            btype = "initial"
            brev = None

        if compaction_mode == "skip" and reconstructed:
            reconstructed[-1][2].extend(chain)
        else:
            reconstructed.append((btype, brev, chain))

    return [s for s in reconstructed if s[2]]


def select_task_subset(
    task_ids: Iterable[Any],
    *,
    subset_size: int,
    seed: int,
) -> list[str]:
    """Deterministically select a fixed subset of task IDs."""
    unique = {str(tid) for tid in task_ids}
    if unique and all(tid.isdigit() for tid in unique):
        ordered = sorted(unique, key=int)
    else:
        ordered = sorted(unique)
    if subset_size <= 0:
        raise ValueError(f"task_subset_size must be positive, got {subset_size}.")
    if subset_size > len(ordered):
        raise ValueError(
            f"task_subset_size ({subset_size}) exceeds available task IDs "
            f"({len(ordered)})."
        )
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[:subset_size]


def convert_rows(
    rows: Sequence[dict[str, Any]],
    *,
    column_names: Sequence[str] | None = None,
    trajectory_field: str = DEFAULT_TRAJECTORY_FIELD,
    row_id_field: str = DEFAULT_ROW_ID_FIELD,
    task_id_field: str = DEFAULT_TASK_ID_FIELD,
    model_name_field: str = DEFAULT_MODEL_NAME_FIELD,
    session_scope: str = "row",
    event_session_id_field: str = "sessionId",
    session_id_prefix: str = DEFAULT_SESSION_ID_PREFIX,
    task_split: str = "all",
    train_fraction: float = 0.8,
    split_seed: int = 42,
    task_subset_size: int | None = None,
    task_subset_seed: int = 42,
    model_name: str | None = None,
    include_sidechain: bool = False,
    include_thinking: bool = False,
    compaction_mode: str = "split",
    reconstruction_mode: str = "dag",
    ordering: str = "trajectory",
    exclude_negative_gaps: bool = False,
    require_complete_gaps: bool = False,
    max_records: int | None = None,
    max_total_tokens: int | None = None,
    selection_seed: int = 42,
    max_turns_per_session: int | None = None,
    include_relative_timeline: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert dataset rows into UniCache raw conversation entries and metadata."""
    if session_scope not in ("row", "event"):
        raise ValueError(
            f"Unsupported session_scope={session_scope!r}; expected 'row' or 'event'."
        )
    if task_split not in ("all", "train", "test"):
        raise ValueError(
            f"Unsupported task_split={task_split!r}; expected 'all', 'train', or 'test'."
        )
    if compaction_mode not in ("split", "skip"):
        raise ValueError(
            f"Unsupported compaction_mode={compaction_mode!r}; expected 'split' or 'skip'."
        )
    if reconstruction_mode not in ("dag", "linear"):
        raise ValueError(
            f"Unsupported reconstruction_mode={reconstruction_mode!r}; "
            "expected 'dag' or 'linear'."
        )
    if ordering not in ("trajectory", "timestamp"):
        raise ValueError(
            f"Unsupported ordering={ordering!r}; expected 'trajectory' or 'timestamp'."
        )
    if "_turn_" in session_id_prefix:
        raise ValueError(
            "session_id_prefix must not contain '_turn_' "
            "(reserved delimiter in OutputSimulator.parser_conv_key)."
        )
    if max_records is not None and max_records <= 0:
        raise ValueError(f"max_records must be positive, got {max_records}.")
    if max_turns_per_session is not None and max_turns_per_session <= 0:
        raise ValueError(
            f"max_turns_per_session must be positive, got {max_turns_per_session}."
        )

    cols = column_names if column_names is not None else (
        list(rows[0].keys()) if rows else []
    )
    if rows or column_names is not None:
        required = [trajectory_field, row_id_field]
        if task_split != "all" or task_subset_size is not None:
            required.append(task_id_field)
        if model_name is not None:
            required.append(model_name_field)
        _validate_columns(cols, required)

    stats = ConversionStats(total_rows=len(rows))
    model_filtered: list[dict[str, Any]] = []
    for row in rows:
        if model_name is not None and row.get(model_name_field) != model_name:
            continue
        model_filtered.append(row)
    stats.rows_after_model_filter = len(model_filtered)

    train_tasks: set[str] = set()
    test_tasks: set[str] = set()
    if task_split == "all":
        partition_rows = model_filtered
        all_partition_task_ids = sorted(
            {str(r[task_id_field]) for r in partition_rows if task_id_field in r}
        )
    else:
        train_tasks, test_tasks = split_task_ids(
            [r[task_id_field] for r in model_filtered],
            train_fraction=train_fraction,
            seed=split_seed,
        )
        keep_tasks = train_tasks if task_split == "train" else test_tasks
        partition_rows = [
            r for r in model_filtered if str(r[task_id_field]) in keep_tasks
        ]
        all_partition_task_ids = sorted(keep_tasks)

    if task_subset_size is not None:
        subset_order = select_task_subset(
            all_partition_task_ids,
            subset_size=task_subset_size,
            seed=task_subset_seed,
        )
        subset_set = set(subset_order)
        selected_rows = [
            r for r in partition_rows if str(r[task_id_field]) in subset_set
        ]
        selected_task_ids = subset_order
    else:
        selected_rows = partition_rows
        selected_task_ids = all_partition_task_ids
    stats.rows_after_task_split = len(selected_rows)

    seen_row_ids: set[str] = set()
    # base_session_id -> list of segment event lists
    # event tuple: (orig_idx, ts_sec, role, text, timeline_info)
    grouped_segments: dict[
        str, list[list[tuple[int, float | None, str, str, dict[str, Any]]]]
    ] = {}
    session_models: dict[str, str] = {}
    session_tasks: dict[str, str] = {}
    compaction_records: list[dict[str, Any]] = []

    for row in selected_rows:
        raw_row_id = row.get(row_id_field)
        if raw_row_id is None or str(raw_row_id).strip() == "":
            stats.missing_or_invalid_session_id += 1
            continue
        row_id_str = str(raw_row_id)
        if session_scope == "row":
            if row_id_str in seen_row_ids:
                raise ValueError(
                    f"Duplicate row-level session ID {row_id_str!r} in "
                    f"--row-id-field={row_id_field!r}."
                )
            seen_row_ids.add(row_id_str)

        raw_traj = row.get(trajectory_field)
        if isinstance(raw_traj, list):
            events = raw_traj
        elif isinstance(raw_traj, str):
            try:
                parsed = json.loads(raw_traj)
            except json.JSONDecodeError:
                stats.invalid_trajectory_json += 1
                continue
            if not isinstance(parsed, list):
                stats.non_list_trajectory += 1
                continue
            events = parsed
        else:
            stats.non_list_trajectory += 1
            continue

        row_task = row.get(task_id_field)
        row_model = row.get(model_name_field)
        row_event_sids: set[str] = set()
        prev_ts: float | None = None

        if reconstruction_mode == "dag" and session_scope == "row":
            dag_segs = _reconstruct_dag_segments(
                events, compaction_mode=compaction_mode
            )
            model_frag = (
                f"_{sanitize_id_token(row_model)}" if row_model is not None else ""
            )
            task_frag = (
                f"t{sanitize_id_token(row_task)}_" if row_task is not None else ""
            )
            base_sid = (
                f"{session_id_prefix}{task_frag}id{sanitize_id_token(row_id_str)}"
                f"{model_frag}"
            )
            if "_turn_" in base_sid:
                raise ValueError(
                    f"Generated session ID {base_sid!r} contains reserved '_turn_'."
                )
            raw_segs_for_row: list[
                list[tuple[int, float | None, str, str, dict[str, Any]]]
            ] = []
            for btype, brev, chain in dag_segs:
                if btype == "compact_boundary" and brev is not None:
                    stats.compaction_boundaries_seen += 1
                    compaction_records.append(
                        {
                            "row_id": row_id_str,
                            "task_id": str(row_task) if row_task is not None else None,
                            "model_name": str(row_model) if row_model is not None else None,
                            "event_index": chain[0][0],
                            "boundary_type": btype,
                            "compact_metadata": brev.get("compactMetadata"),
                            "logical_parent_uuid": brev.get("logicalParentUuid"),
                        }
                    )
                elif btype == "isCompactSummary_without_boundary" and brev is not None:
                    compaction_records.append(
                        {
                            "row_id": row_id_str,
                            "task_id": str(row_task) if row_task is not None else None,
                            "model_name": str(row_model) if row_model is not None else None,
                            "event_index": chain[0][0],
                            "boundary_type": btype,
                            "compact_metadata": None,
                            "logical_parent_uuid": brev.get("parentUuid"),
                        }
                    )
                seg_items: list[tuple[int, float | None, str, str, dict[str, Any]]] = []
                for idx, event in chain:
                    ev_type = event.get("type")
                    if ev_type not in ("user", "assistant"):
                        stats.skipped_event_type += 1
                        continue
                    if not include_sidechain and bool(event.get("isSidechain", False)):
                        stats.skipped_sidechain += 1
                        continue
                    if bool(event.get("isMeta", False)):
                        stats.skipped_meta += 1
                        continue
                    is_cs = bool(event.get("isCompactSummary", False))
                    if is_cs:
                        stats.compact_summaries_seen += 1
                        if compaction_mode == "skip":
                            stats.skipped_compact_summary += 1
                            continue
                    if bool(event.get("isApiErrorMessage", False)):
                        stats.skipped_api_error += 1
                        continue

                    ts = _parse_iso_timestamp(event.get("timestamp"))
                    if ts is not None:
                        if prev_ts is not None and ts < prev_ts:
                            stats.out_of_order_events_raw += 1
                        prev_ts = ts

                    ev_sid = event.get(event_session_id_field)
                    if ev_sid is not None and str(ev_sid).strip() != "":
                        row_event_sids.add(str(ev_sid))

                    text = serialize_message_content(
                        event,
                        include_thinking=include_thinking,
                        stats=stats,
                    )
                    if not text:
                        stats.empty_serialized_events += 1
                        continue

                    tool_ids, is_parallel_tu = _extract_tool_ids(event)
                    tl_info = {
                        "kind": _classify_event_kind(event),
                        "role": ev_type,
                        "msg_id": (event.get("message") or {}).get("id")
                        if isinstance(event.get("message"), dict)
                        else None,
                        "tool_ids": tool_ids,
                        "parallel_tu": is_parallel_tu,
                        "row_id": row_id_str,
                        "task_id": str(row_task) if row_task is not None else None,
                        "model_name": str(row_model) if row_model is not None else None,
                        "event_sid": str(ev_sid) if ev_sid is not None else None,
                    }
                    seg_items.append((idx, ts, ev_type, text, tl_info))
                if seg_items:
                    raw_segs_for_row.append(seg_items)
            if raw_segs_for_row:
                grouped_segments[base_sid] = raw_segs_for_row
                if row_model is not None:
                    session_models[base_sid] = str(row_model)
                if row_task is not None:
                    session_tasks[base_sid] = str(row_task)
            if len(row_event_sids) > 1:
                stats.rows_with_multiple_event_session_ids += 1
            continue

        # Legacy linear / event-scoped path
        # Track active segment index per base_session_id within this row
        active_seg_idx: dict[str, int] = {}
        last_was_compact_boundary: dict[str, bool] = {}

        for idx, event in enumerate(events):
            if not isinstance(event, dict):
                stats.non_dict_event += 1
                continue

            ev_type = event.get("type")
            is_compact_boundary = (
                ev_type == "system" and event.get("subtype") == "compact_boundary"
            )
            is_compact_summary = bool(event.get("isCompactSummary", False))

            if is_compact_boundary:
                stats.skipped_event_type += 1
                if compaction_mode == "split":
                    stats.compaction_boundaries_seen += 1
                    compaction_records.append(
                        {
                            "row_id": row_id_str,
                            "task_id": str(row_task) if row_task is not None else None,
                            "model_name": str(row_model) if row_model is not None else None,
                            "event_index": idx,
                            "boundary_type": "compact_boundary",
                            "compact_metadata": event.get("compactMetadata"),
                            "logical_parent_uuid": event.get("logicalParentUuid"),
                        }
                    )
                    # Determine target base session ID if possible
                    if session_scope == "row":
                        model_frag = (
                            f"_{sanitize_id_token(row_model)}"
                            if row_model is not None
                            else ""
                        )
                        task_frag = (
                            f"t{sanitize_id_token(row_task)}_"
                            if row_task is not None
                            else ""
                        )
                        base_sid = (
                            f"{session_id_prefix}{task_frag}"
                            f"id{sanitize_id_token(row_id_str)}{model_frag}"
                        )
                    else:
                        ev_sid = event.get(event_session_id_field)
                        if ev_sid is None or str(ev_sid).strip() == "":
                            continue
                        base_sid = (
                            f"{session_id_prefix}"
                            f"row{sanitize_id_token(row_id_str)}_"
                            f"sid{sanitize_id_token(ev_sid)}"
                        )
                    segs = grouped_segments.setdefault(base_sid, [[]])
                    if segs[-1]:
                        segs.append([])
                    active_seg_idx[base_sid] = len(segs) - 1
                    last_was_compact_boundary[base_sid] = True
                continue

            if ev_type not in ("user", "assistant"):
                stats.skipped_event_type += 1
                continue
            if not include_sidechain and bool(event.get("isSidechain", False)):
                stats.skipped_sidechain += 1
                continue
            if bool(event.get("isMeta", False)):
                stats.skipped_meta += 1
                continue
            if is_compact_summary and compaction_mode == "skip":
                stats.skipped_compact_summary += 1
                continue
            if bool(event.get("isApiErrorMessage", False)):
                stats.skipped_api_error += 1
                continue

            ts = _parse_iso_timestamp(event.get("timestamp"))
            if ts is not None:
                if prev_ts is not None and ts < prev_ts:
                    stats.out_of_order_events_raw += 1
                prev_ts = ts

            ev_sid = event.get(event_session_id_field)
            if ev_sid is not None and str(ev_sid).strip() != "":
                row_event_sids.add(str(ev_sid))

            if session_scope == "event":
                if ev_sid is None or str(ev_sid).strip() == "":
                    stats.missing_or_invalid_session_id += 1
                    continue
                base_sid = (
                    f"{session_id_prefix}"
                    f"row{sanitize_id_token(row_id_str)}_"
                    f"sid{sanitize_id_token(ev_sid)}"
                )
            else:
                model_frag = (
                    f"_{sanitize_id_token(row_model)}" if row_model is not None else ""
                )
                task_frag = (
                    f"t{sanitize_id_token(row_task)}_"
                    if row_task is not None
                    else ""
                )
                base_sid = (
                    f"{session_id_prefix}{task_frag}id{sanitize_id_token(row_id_str)}"
                    f"{model_frag}"
                )

            if "_turn_" in base_sid:
                raise ValueError(
                    f"Generated session ID {base_sid!r} contains reserved '_turn_'."
                )

            segs = grouped_segments.setdefault(base_sid, [[]])
            if is_compact_summary and compaction_mode == "split":
                stats.compact_summaries_seen += 1
                if not last_was_compact_boundary.get(base_sid, False):
                    # Older Claude Code format: isCompactSummary without compact_boundary.
                    compaction_records.append(
                        {
                            "row_id": row_id_str,
                            "task_id": str(row_task) if row_task is not None else None,
                            "model_name": str(row_model) if row_model is not None else None,
                            "event_index": idx,
                            "boundary_type": "isCompactSummary_without_boundary",
                            "compact_metadata": None,
                            "logical_parent_uuid": event.get("parentUuid"),
                        }
                    )
                    if segs[-1]:
                        segs.append([])
                    active_seg_idx[base_sid] = len(segs) - 1
            last_was_compact_boundary[base_sid] = False

            text = serialize_message_content(
                event,
                include_thinking=include_thinking,
                stats=stats,
            )
            if not text:
                stats.empty_serialized_events += 1
                continue

            tool_ids, is_parallel_tu = _extract_tool_ids(event)
            tl_info = {
                "kind": _classify_event_kind(event),
                "role": ev_type,
                "msg_id": (event.get("message") or {}).get("id")
                if isinstance(event.get("message"), dict)
                else None,
                "tool_ids": tool_ids,
                "parallel_tu": is_parallel_tu,
                "row_id": row_id_str,
                "task_id": str(row_task) if row_task is not None else None,
                "model_name": str(row_model) if row_model is not None else None,
                "event_sid": str(ev_sid) if ev_sid is not None else None,
            }
            segs[active_seg_idx.get(base_sid, len(segs) - 1)].append(
                (idx, ts, ev_type, text, tl_info)
            )
            if row_model is not None:
                session_models[base_sid] = str(row_model)
            if row_task is not None:
                session_tasks[base_sid] = str(row_task)

        if len(row_event_sids) > 1:
            stats.rows_with_multiple_event_session_ids += 1

    candidate_sessions: list[dict[str, Any]] = []
    compaction_lineage: list[dict[str, Any]] = []

    for base_sid in sorted(grouped_segments.keys()):
        raw_segs = [s for s in grouped_segments[base_sid] if s]
        if not raw_segs:
            stats.dropped_sessions_no_complete_turn += 1
            continue

        valid_segs: list[
            tuple[
                int,
                list[dict[str, str]],
                list[list[tuple[int, float | None, str, str, dict[str, Any]]]],
                list[tuple[int, float | None, str, str, dict[str, Any]]],
            ]
        ] = []
        for seg_idx, ev_items in enumerate(raw_segs):
            if ordering == "timestamp":
                ev_items = sorted(
                    ev_items,
                    key=lambda item: (
                        item[1] is None,
                        item[1] if item[1] is not None else 0.0,
                        item[0],
                    ),
                )
            conversations, turn_groups = normalize_to_alternating_turns_with_events(
                ev_items, stats=stats
            )
            if not conversations:
                continue
            if max_turns_per_session is not None:
                conversations = conversations[: 2 * max_turns_per_session]
                turn_groups = turn_groups[: 2 * max_turns_per_session]
            valid_segs.append((seg_idx, conversations, turn_groups, ev_items))

        if not valid_segs:
            stats.dropped_sessions_no_complete_turn += 1
            continue

        multi_seg = len(valid_segs) > 1
        if multi_seg:
            stats.sessions_split_by_compaction += 1
            stats.compaction_segments_emitted += len(valid_segs)

        for out_idx, (orig_seg_idx, conversations, turn_groups, ev_items) in enumerate(
            valid_segs
        ):
            emitted_id = f"{base_sid}_seg{out_idx}" if multi_seg else base_sid
            num_turns = len(conversations) // 2

            # Compute inter-turn gaps: next_turn_first_user_ts - prev_turn_last_assistant_ts
            gaps_seconds: dict[str, float] = {}
            has_neg_gap = False
            has_missing_gap = False
            for k in range(num_turns - 1):
                prev_asst_group = turn_groups[2 * k + 1]
                next_user_group = turn_groups[2 * (k + 1)]
                t_prev_end = prev_asst_group[-1][1]
                t_next_start = next_user_group[0][1]
                if t_prev_end is None or t_next_start is None:
                    stats.missing_gap_timestamps += 1
                    has_missing_gap = True
                else:
                    gap = round(t_next_start - t_prev_end, 6)
                    if gap < 0.0:
                        stats.negative_gaps_found += 1
                        has_neg_gap = True
                    elif gap == 0.0:
                        stats.zero_gaps_found += 1
                        gaps_seconds[str(k + 2)] = 0.0
                    else:
                        stats.positive_gaps_found += 1
                        gaps_seconds[str(k + 2)] = gap

            if exclude_negative_gaps and has_neg_gap:
                stats.excluded_sessions_negative_gap += 1
                continue
            if require_complete_gaps and has_missing_gap:
                stats.excluded_sessions_missing_gap_ts += 1
                continue

            # Approximate cumulative input tokens for deterministic budget selection
            cum_chars = 0
            est_in_toks = 0
            for k in range(num_turns):
                cum_chars += len(conversations[2 * k]["value"])
                est_in_toks += max(1, int(cum_chars / 3.5)) + 30
                cum_chars += len(conversations[2 * k + 1]["value"])

            first_tl = ev_items[0][4]
            source_sids = sorted(
                {item[4]["event_sid"] for item in ev_items if item[4].get("event_sid")}
            )
            candidate_sessions.append(
                {
                    "id": emitted_id,
                    "base_sid": base_sid,
                    "conversations": conversations,
                    "ev_items": ev_items,
                    "gaps_seconds": gaps_seconds,
                    "num_turns": num_turns,
                    "est_in_tokens": est_in_toks,
                    "out_idx": out_idx,
                    "orig_seg_idx": orig_seg_idx,
                    "num_segments": len(valid_segs),
                    "multi_seg": multi_seg,
                    "source_row_id": first_tl.get("row_id"),
                    "task_id": first_tl.get("task_id"),
                    "model_name": first_tl.get("model_name"),
                    "source_session_ids": source_sids,
                }
            )

    if max_total_tokens is not None:
        if max_total_tokens <= 0:
            raise ValueError(f"max_total_tokens must be positive, got {max_total_tokens}.")
        sel_rng = random.Random(selection_seed)
        sel_rng.shuffle(candidate_sessions)

    entries: list[dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    relative_timelines: dict[str, dict[str, Any]] = {}
    sidecar_sessions: dict[str, dict[str, Any]] = {}
    selected_est_tokens = 0
    selected_task_id_set: set[str] = set()

    for cand in candidate_sessions:
        if max_records is not None and len(entries) >= max_records:
            break
        if (
            max_total_tokens is not None
            and entries
            and selected_est_tokens + cand["est_in_tokens"] > max_total_tokens
        ):
            break

        emitted_id = cand["id"]
        conversations = cand["conversations"]
        ev_items = cand["ev_items"]
        base_sid = cand["base_sid"]
        entries.append({"id": emitted_id, "conversations": conversations})
        stats.emitted_sessions += 1
        stats.emitted_turns += cand["num_turns"]
        selected_est_tokens += cand["est_in_tokens"]
        if cand["task_id"] is not None:
            selected_task_id_set.add(cand["task_id"])
        if base_sid in session_models:
            model_counts[session_models[base_sid]] += 1
        if cand["multi_seg"]:
            compaction_lineage.append(
                {
                    "emitted_session_id": emitted_id,
                    "source_session_id": base_sid,
                    "segment_index": cand["out_idx"],
                    "original_segment_index": cand["orig_seg_idx"],
                    "num_segments": cand["num_segments"],
                    "num_turns": cand["num_turns"],
                }
            )
        sidecar_sessions[emitted_id] = {
            "source_row_id": cand["source_row_id"],
            "task_id": cand["task_id"],
            "model_name": cand["model_name"],
            "source_session_ids": cand["source_session_ids"],
            "segment_index": cand["out_idx"],
            "num_segments": cand["num_segments"],
            "num_turns": cand["num_turns"],
            "gaps_seconds": cand["gaps_seconds"],
        }
        if include_relative_timeline:
            valid_ts = [item[1] for item in ev_items if item[1] is not None]
            t0 = min(valid_ts) if valid_ts else None
            span_s = (max(valid_ts) - t0) if (t0 is not None and valid_ts) else None
            events_meta = []
            for orig_idx, ts, role, _, tl in ev_items:
                events_meta.append(
                    {
                        "idx": orig_idx,
                        "offset_s": round(ts - t0, 6)
                        if (t0 is not None and ts is not None)
                        else None,
                        "kind": tl["kind"],
                        "role": role,
                        "msg_id": tl["msg_id"],
                        "tool_ids": tl["tool_ids"],
                        "parallel_tu": tl["parallel_tu"],
                    }
                )
            relative_timelines[emitted_id] = {
                "source_session_id": base_sid,
                "segment_index": cand["out_idx"],
                "span_s": round(span_s, 6) if span_s is not None else None,
                "events": events_meta,
            }

    timing_sidecar = {
        "schema_version": 1,
        "timing_mode": "reconstructed_closed_loop",
        "gap_definition": "next_turn_first_user_ts - prev_turn_last_assistant_ts",
        "timestamp_semantics": (
            "Derived from client-side Claude Code JSONL event timestamps; "
            "scheduled closed-loop as prev_turn_finish + reconstructed_gap."
        ),
        "raw_data_sha256": None,
        "session_data_sha256": None,
        "sessions": sidecar_sessions,
    }

    metadata: dict[str, Any] = {
        "timing_mode": "reconstructed_closed_loop"
        if (exclude_negative_gaps and require_complete_gaps)
        else "synthetic",
        "timing_note": (
            "Reconstructed inter-turn gaps (next_turn_first_user_ts - "
            "prev_turn_last_assistant_ts) stored in timing sidecar for closed-loop "
            "scheduling (prev_turn_finish + reconstructed_gap)."
        ),
        "session_id_prefix": session_id_prefix,
        "agentic_routing_compatible": session_id_prefix.startswith("alfred_"),
        "session_scope": session_scope,
        "reconstruction_mode": reconstruction_mode,
        "compaction_mode": compaction_mode,
        "ordering": ordering,
        "exclude_negative_gaps": exclude_negative_gaps,
        "require_complete_gaps": require_complete_gaps,
        "include_sidechain": include_sidechain,
        "include_thinking": include_thinking,
        "model_name_filter": model_name,
        "max_records": max_records,
        "max_total_tokens": max_total_tokens,
        "selection_seed": selection_seed if max_total_tokens is not None else None,
        "selected_estimated_input_tokens": selected_est_tokens,
        "selected_session_task_ids": sorted(
            selected_task_id_set,
            key=lambda x: int(x) if x.isdigit() else x,
        ),
        "max_turns_per_session": max_turns_per_session,
        "task_split": {
            "partition": task_split,
            "train_fraction": train_fraction if task_split != "all" else None,
            "seed": split_seed if task_split != "all" else None,
            "num_partition_task_ids": len(all_partition_task_ids),
            "task_subset_size": task_subset_size,
            "task_subset_seed": task_subset_seed if task_subset_size is not None else None,
            "num_selected_task_ids": len(selected_task_ids),
            "selected_task_ids": selected_task_ids,
        },
        "emitted_model_counts": dict(sorted(model_counts.items())),
        "compaction": {
            "events": compaction_records,
            "lineage": compaction_lineage,
        },
        "relative_timeline": {
            "status": "diagnostic_non_authoritative_client_jsonl_timestamps",
            "replay_enabled": False,
            "sessions": relative_timelines,
        },
        "timing_sidecar": timing_sidecar,
        "stats": asdict(stats),
    }
    return entries, metadata


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def finalize_tokenized_session_data(
    session_data_path: Path,
    timing_sidecar_path: Path,
    *,
    max_model_len: int | None = None,
) -> dict[str, Any]:
    """Enforce max_model_len on tokenized JSONL, validate sidecar alignment, and bind SHA-256."""
    sidecar = json.loads(timing_sidecar_path.read_text(encoding="utf-8"))
    sidecar_sessions: dict[str, dict[str, Any]] = sidecar.get("sessions", {})

    trimmed_sessions = 0
    dropped_sessions = 0
    excluded_turns = 0
    retained_sessions = 0
    retained_turns = 0
    updated_lines: list[str] = []
    seen_sids: set[str] = set()

    with open(session_data_path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or len(obj) != 1:
                raise ValueError(f"{session_data_path}:{line_no}: expected single-key session dict")
            sid, rec = next(iter(obj.items()))
            if sid in seen_sids:
                raise ValueError(f"{session_data_path}:{line_no}: duplicate session ID {sid!r}")
            seen_sids.add(sid)
            if sid not in sidecar_sessions:
                raise ValueError(f"Timing sidecar missing session {sid!r}")

            num_turns = int(rec["num_turns"])
            keep_turns = num_turns
            if max_model_len is not None:
                for k in range(1, num_turns + 1):
                    td = rec[f"turn_{k}"]
                    combined = len(td["input_ids"]) + len(td["response_ids"])
                    if combined > max_model_len:
                        keep_turns = k - 1
                        break

            if keep_turns < num_turns:
                excluded_turns += num_turns - keep_turns
                if keep_turns == 0:
                    dropped_sessions += 1
                    sidecar_sessions.pop(sid, None)
                    continue
                trimmed_sessions += 1
                new_rec = {"id": sid, "num_turns": keep_turns}
                for k in range(1, keep_turns + 1):
                    new_rec[f"turn_{k}"] = rec[f"turn_{k}"]
                rec = new_rec
                sc_entry = sidecar_sessions[sid]
                sc_entry["num_turns"] = keep_turns
                sc_entry["gaps_seconds"] = {
                    str(k): sc_entry["gaps_seconds"][str(k)]
                    for k in range(2, keep_turns + 1)
                }

            # Validate 1:1 sidecar alignment for retained turns
            sc_entry = sidecar_sessions[sid]
            gaps = sc_entry.get("gaps_seconds", {})
            if "1" in gaps:
                raise ValueError(f"Session {sid!r}: turn_1 must not have an inter-turn gap")
            expected_keys = {str(k) for k in range(2, keep_turns + 1)}
            actual_keys = set(gaps.keys())
            if actual_keys != expected_keys:
                raise ValueError(
                    f"Session {sid!r}: gap keys {sorted(actual_keys)} != expected {sorted(expected_keys)}"
                )
            for gk, gv in gaps.items():
                if not isinstance(gv, (int, float)) or gv < 0.0:
                    raise ValueError(f"Session {sid!r} turn {gk}: invalid gap {gv!r}")

            retained_sessions += 1
            retained_turns += keep_turns
            updated_lines.append(json.dumps({sid: rec}, ensure_ascii=False))

    extra_sidecar = set(sidecar_sessions.keys()) - seen_sids
    if extra_sidecar:
        raise ValueError(f"Timing sidecar has extra session(s) not in JSONL: {sorted(extra_sidecar)[:5]}")

    if max_model_len is not None and (trimmed_sessions > 0 or dropped_sessions > 0):
        session_data_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

    sidecar["session_data_sha256"] = _sha256_file(session_data_path)
    sidecar["max_model_len_applied"] = max_model_len
    sidecar["finalization_stats"] = {
        "retained_sessions": retained_sessions,
        "retained_turns": retained_turns,
        "oversized_sessions_trimmed": trimmed_sessions,
        "oversized_sessions_dropped": dropped_sessions,
        "excluded_oversized_turns": excluded_turns,
    }
    timing_sidecar_path.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return sidecar["finalization_stats"]


def resolve_hf_revision_sha(dataset_name: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        return getattr(HfApi().dataset_info(dataset_name, revision=revision), "sha", None)
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert zai-org/CC-Bench-trajectories into UniCache raw "
            "conversation JSON compatible with prepare_session_data.py."
        )
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional sidecar JSON path (default: <output>.meta.json).",
    )
    parser.add_argument(
        "--timing-sidecar",
        type=Path,
        default=None,
        help="Optional path to write closed-loop inter-turn timing sidecar JSON.",
    )
    parser.add_argument(
        "--finalize-tokenized",
        action="store_true",
        help="Post-process tokenized JSONL + timing sidecar for max_model_len and SHA-256 binding.",
    )
    parser.add_argument("--session-data", type=Path, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--trajectory-field", default=DEFAULT_TRAJECTORY_FIELD)
    parser.add_argument("--row-id-field", default=DEFAULT_ROW_ID_FIELD)
    parser.add_argument("--task-id-field", default=DEFAULT_TASK_ID_FIELD)
    parser.add_argument("--model-name-field", default=DEFAULT_MODEL_NAME_FIELD)
    parser.add_argument(
        "--session-scope", choices=("row", "event"), default="row"
    )
    parser.add_argument("--event-session-id-field", default="sessionId")
    parser.add_argument(
        "--session-id-prefix",
        default=DEFAULT_SESSION_ID_PREFIX,
        help=(
            "Prefix for emitted session IDs. Keep 'alfred_' prefix so unmodified "
            "SimpleHYBRID classifies sessions as MULTI_TURN_AGENTIC."
        ),
    )
    parser.add_argument(
        "--task-split", choices=("all", "train", "test"), default="all"
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--task-subset-size",
        type=int,
        default=None,
        help="Optional deterministic subset size of task IDs from the selected partition.",
    )
    parser.add_argument(
        "--task-subset-seed",
        type=int,
        default=42,
        help="Deterministic seed used with --task-subset-size (default: 42).",
    )
    parser.add_argument(
        "--compaction-mode",
        choices=("split", "skip"),
        default="split",
        help=(
            "Handle genuine context compaction (compact_boundary / isCompactSummary): "
            "'split' starts a fresh compacted session segment (default); "
            "'skip' drops isCompactSummary events."
        ),
    )
    parser.add_argument(
        "--reconstruction-mode",
        choices=("dag", "linear"),
        default="dag",
        help="Reconstruct conversation chains via parentUuid DAG (default) or linear order.",
    )
    parser.add_argument("--exclude-negative-gaps", action="store_true")
    parser.add_argument("--require-complete-gaps", action="store_true")
    parser.add_argument("--no-relative-timeline", action="store_true")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--include-sidechain", action="store_true")
    parser.add_argument("--include-thinking", action="store_true")
    parser.add_argument(
        "--ordering", choices=("trajectory", "timestamp"), default="trajectory"
    )
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--max-turns-per-session", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.finalize_tokenized:
        if args.session_data is None or args.timing_sidecar is None:
            raise SystemExit(
                "--finalize-tokenized requires --session-data and --timing-sidecar."
            )
        fstats = finalize_tokenized_session_data(
            args.session_data,
            args.timing_sidecar,
            max_model_len=args.max_model_len,
        )
        print(
            f"Finalized {fstats['retained_sessions']} sessions "
            f"({fstats['retained_turns']} turns) | "
            f"trimmed={fstats['oversized_sessions_trimmed']} "
            f"dropped={fstats['oversized_sessions_dropped']} "
            f"excluded_turns={fstats['excluded_oversized_turns']}"
        )
        return 0

    if args.output is None:
        raise SystemExit("--output is required unless --finalize-tokenized is set.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        print(
            "Error: the 'datasets' library is required (pip install datasets).",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    load_kwargs: dict[str, Any] = {"split": args.split}
    if args.config is not None:
        load_kwargs["name"] = args.config
    if args.revision is not None:
        load_kwargs["revision"] = args.revision

    dataset = load_dataset(args.dataset_name, **load_kwargs)
    rows = [dataset[i] for i in range(len(dataset))]
    entries, metadata = convert_rows(
        rows,
        column_names=list(dataset.column_names),
        trajectory_field=args.trajectory_field,
        row_id_field=args.row_id_field,
        task_id_field=args.task_id_field,
        model_name_field=args.model_name_field,
        session_scope=args.session_scope,
        event_session_id_field=args.event_session_id_field,
        session_id_prefix=args.session_id_prefix,
        task_split=args.task_split,
        train_fraction=args.train_fraction,
        split_seed=args.split_seed,
        task_subset_size=args.task_subset_size,
        task_subset_seed=args.task_subset_seed,
        model_name=args.model_name,
        include_sidechain=args.include_sidechain,
        include_thinking=args.include_thinking,
        compaction_mode=args.compaction_mode,
        reconstruction_mode=args.reconstruction_mode,
        ordering=args.ordering,
        exclude_negative_gaps=args.exclude_negative_gaps,
        require_complete_gaps=args.require_complete_gaps,
        max_records=args.max_records,
        max_total_tokens=args.max_total_tokens,
        selection_seed=args.selection_seed,
        max_turns_per_session=args.max_turns_per_session,
        include_relative_timeline=not args.no_relative_timeline,
    )
    ds_info = {
        "name": args.dataset_name,
        "requested_revision": args.revision or "default (main)",
        "resolved_revision_sha": resolve_hf_revision_sha(
            args.dataset_name, args.revision
        ),
        "config": args.config or "default",
        "split": args.split,
    }
    metadata["dataset"] = ds_info

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    raw_sha = _sha256_file(args.output)
    timing_sidecar = metadata.pop("timing_sidecar")
    timing_sidecar["dataset"] = ds_info
    timing_sidecar["raw_data_sha256"] = raw_sha

    if args.timing_sidecar is not None:
        args.timing_sidecar.parent.mkdir(parents=True, exist_ok=True)
        args.timing_sidecar.write_text(
            json.dumps(timing_sidecar, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Timing sidecar -> {args.timing_sidecar}")

    meta_path = (
        args.metadata_output
        if args.metadata_output is not None
        else args.output.with_suffix(args.output.suffix + ".meta.json")
    )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    stats = metadata["stats"]
    print(
        f"Converted {stats['emitted_sessions']} sessions "
        f"({stats['emitted_turns']} turns) -> {args.output}"
    )
    print(
        f"Task split={args.task_split} "
        f"({metadata['task_split']['num_selected_task_ids']} task IDs) | "
        f"timing_mode={metadata['timing_mode']} | "
        f"agentic_routing={metadata['agentic_routing_compatible']}"
    )
    print(f"Metadata sidecar -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
