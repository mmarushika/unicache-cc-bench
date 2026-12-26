# SPDX-License-Identifier: Apache-2.0
"""Estimate log-normal parameters for CC-Bench inter-turn intervals.

Following UniCache.md (Sections 4.1 and 6.1), this script loads
``zai-org/CC-Bench-trajectories`` via Hugging Face ``datasets``, extracts
ordered turn timestamps within each trajectory/session, computes strictly
positive consecutive inter-turn gaps in seconds, splits data by whole
session/trajectory, and computes the log-normal maximum-likelihood
estimates on the training partition only:

    mu = mean(log(gap))
    sigma = population_std(log(gap))   # ddof = 0

Dataset schema inspected on ``zai-org/CC-Bench-trajectories``:
- Each row is one trajectory/session (not one turn), with columns such as
  ``id``, ``task_id``, ``trajectory``, ``model_name``, ``task_category``,
  ``user_messages``, ``assistant_messages``, token/tool counters.
- ``trajectory`` is a JSON-encoded list of Claude Code event dicts.
- Events carry ``type`` (``user``, ``assistant``, ``system``, ``summary``),
  ``sessionId``, ``isSidechain``, ``message``, and ISO-8601 UTC ``timestamp``
  strings (e.g. ``2025-09-25T01:58:00.944Z``). ``summary`` events lack
  ``timestamp`` and ``sessionId``.
- Because turn definition and session grouping can vary (e.g., row ``id``
  vs. inner ``sessionId``, ``user`` vs. ``user``+``assistant`` events,
  sidechain filtering, list order vs. timestamp sort), all relevant fields
  and filters are configurable via CLI flags. Missing configured fields or
  ambiguous numeric timestamp units raise a clear error instead of guessing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

DEFAULT_DATASET_NAME = "zai-org/CC-Bench-trajectories"
DEFAULT_SPLIT = "train"
DEFAULT_TRAJECTORY_FIELD = "trajectory"
DEFAULT_SESSION_ID_FIELD = "id"
DEFAULT_EVENT_SESSION_ID_FIELD = "sessionId"
DEFAULT_TIMESTAMP_FIELD = "timestamp"
DEFAULT_EVENT_TYPE_FIELD = "type"
DEFAULT_SIDECHAIN_FIELD = "isSidechain"
DEFAULT_MESSAGE_FIELD = "message"
DEFAULT_EVENT_TYPES = ("user",)
DEFAULT_PERCENTILES = (5.0, 10.0, 25.0, 50.0, 75.0, 80.0, 90.0, 95.0, 99.0)

_UNIT_TO_SECONDS = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}

_NORMAL = statistics.NormalDist(0.0, 1.0)


@dataclass
class ExclusionCounts:
    """Counters for excluded records, events, and candidate gaps."""

    invalid_trajectory_json: int = 0
    non_list_trajectory: int = 0
    non_dict_event: int = 0
    filtered_out_event_type: int = 0
    filtered_out_sidechain: int = 0
    filtered_out_user_content: int = 0
    missing_or_invalid_session_id: int = 0
    missing_timestamp: int = 0
    invalid_timestamp: int = 0
    zero_gaps: int = 0
    negative_gaps: int = 0
    invalid_gaps: int = 0
    out_of_order_pairs_raw: int = 0


@dataclass
class PartitionGapStats:
    """Summary of positive gaps and exclusions within one split partition."""

    num_sessions: int
    sessions_with_positive_gaps: int
    num_positive_gaps: int
    zero_gaps: int
    negative_gaps: int
    invalid_gaps: int
    out_of_order_pairs_raw: int
    gaps_seconds: list[float] = field(repr=False)


@dataclass
class ExtractionResult:
    """Extracted sessions and dataset-level accounting."""

    sessions: dict[str, list[float]]
    exclusions: ExclusionCounts
    detected_timestamp_units: Counter[str]
    resolved_unit: str
    total_rows: int
    rows_selected: int
    rows_with_multiple_event_session_ids: int
    total_events: int
    sidechain_events_seen: int
    event_type_counts: Counter[str]


def parse_timestamp_to_seconds(
    value: Any,
    timestamp_unit: str = "auto",
) -> tuple[float | None, str | None]:
    """Parse a timestamp value into seconds.

    Returns ``(seconds, detected_kind)`` when valid, or ``(None, reason)``
    when missing or invalid. Raises ``ValueError`` for ambiguous numeric
    timestamps when ``timestamp_unit == "auto"``.
    """
    if value is None:
        return None, "missing"

    if isinstance(value, bool):
        return None, "invalid"

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return None, "invalid"
        return value.astimezone(timezone.utc).timestamp(), "iso8601"

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None, "missing"
        if timestamp_unit in _UNIT_TO_SECONDS:
            try:
                numeric = float(stripped)
            except ValueError:
                return None, "invalid"
            if not math.isfinite(numeric):
                return None, "invalid"
            return numeric * _UNIT_TO_SECONDS[timestamp_unit], timestamp_unit

        iso_str = stripped[:-1] + "+00:00" if stripped.endswith("Z") else stripped
        try:
            dt = datetime.fromisoformat(iso_str)
        except ValueError:
            return None, "invalid"
        if dt.tzinfo is None:
            # Avoid silently assuming a timezone for naive ISO timestamps.
            return None, "invalid"
        return dt.astimezone(timezone.utc).timestamp(), "iso8601"

    if isinstance(value, (int, float)):
        if timestamp_unit == "auto":
            raise ValueError(
                "Numeric timestamp encountered with --timestamp-unit=auto. "
                "Specify an explicit unit (s, ms, us, or ns) instead of "
                "guessing."
            )
        if timestamp_unit == "iso8601":
            return None, "invalid"
        numeric = float(value)
        if not math.isfinite(numeric):
            return None, "invalid"
        return numeric * _UNIT_TO_SECONDS[timestamp_unit], timestamp_unit

    return None, "invalid"


def _classify_user_content(event: dict[str, Any], message_field: str) -> str:
    """Classify a Claude Code user event payload as prompt, tool_result, or other."""
    message = event.get(message_field)
    if not isinstance(message, dict):
        return "other"
    content = message.get("content")
    if isinstance(content, str):
        return "prompt"
    if isinstance(content, list):
        item_types = {
            item.get("type") for item in content if isinstance(item, dict)
        }
        if "tool_result" in item_types:
            return "tool_result"
        if "text" in item_types:
            return "prompt"
    return "other"


def _validate_required_columns(
    column_names: Sequence[str],
    required_columns: Sequence[tuple[str, str]],
) -> None:
    """Raise a clear error if any configured dataset column is missing."""
    available = set(column_names)
    missing = [
        f"{flag}={col!r}" for flag, col in required_columns if col not in available
    ]
    if missing:
        raise ValueError(
            "Dataset is missing required configured column(s): "
            f"{', '.join(missing)}. Available columns: {sorted(available)}"
        )


def _decode_trajectory(raw_value: Any) -> list[Any]:
    """Decode a trajectory column value into a list of events."""
    if isinstance(raw_value, list):
        return raw_value
    if isinstance(raw_value, str):
        parsed = json.loads(raw_value)
        if not isinstance(parsed, list):
            raise TypeError(f"Expected JSON list, got {type(parsed).__name__}")
        return parsed
    raise TypeError(
        f"Expected list or JSON string trajectory, got {type(raw_value).__name__}"
    )


def extract_session_timestamps(
    rows: Iterable[dict[str, Any]],
    *,
    column_names: Sequence[str] | None = None,
    trajectory_field: str = DEFAULT_TRAJECTORY_FIELD,
    session_scope: str = "row",
    session_id_field: str = DEFAULT_SESSION_ID_FIELD,
    event_session_id_field: str = DEFAULT_EVENT_SESSION_ID_FIELD,
    timestamp_field: str = DEFAULT_TIMESTAMP_FIELD,
    timestamp_unit: str = "auto",
    event_type_field: str = DEFAULT_EVENT_TYPE_FIELD,
    event_types: Sequence[str] = DEFAULT_EVENT_TYPES,
    exclude_sidechain: bool = False,
    sidechain_field: str = DEFAULT_SIDECHAIN_FIELD,
    message_field: str = DEFAULT_MESSAGE_FIELD,
    user_content_kind: str = "all",
    model_name: str | None = None,
    model_name_field: str = "model_name",
) -> ExtractionResult:
    """Extract per-session turn timestamps (in seconds) from dataset rows."""
    if session_scope not in ("row", "event"):
        raise ValueError(
            f"Unsupported session_scope={session_scope!r}; expected 'row' or 'event'."
        )
    if user_content_kind not in ("all", "prompt", "tool_result"):
        raise ValueError(
            f"Unsupported user_content_kind={user_content_kind!r}; "
            "expected 'all', 'prompt', or 'tool_result'."
        )
    if timestamp_unit not in ("auto", "iso8601", *_UNIT_TO_SECONDS.keys()):
        raise ValueError(f"Unsupported timestamp_unit={timestamp_unit!r}.")

    required: list[tuple[str, str]] = [("--trajectory-field", trajectory_field)]
    if session_scope == "row":
        required.append(("--session-id-field", session_id_field))
    if model_name is not None:
        required.append(("--model-name-field", model_name_field))

    if column_names is not None:
        _validate_required_columns(column_names, required)

    include_all_types = len(event_types) == 1 and event_types[0] == "all"
    allowed_types = set(event_types)

    exclusions = ExclusionCounts()
    sessions: dict[str, list[float]] = {}
    detected_units: Counter[str] = Counter()
    event_type_counts: Counter[str] = Counter()
    total_rows = 0
    rows_selected = 0
    rows_with_multiple_event_sids = 0
    total_events = 0
    sidechain_events_seen = 0
    saw_timestamp_field = False
    saw_event_session_id_field = False
    saw_event_type_field = False

    for row_idx, row in enumerate(rows):
        total_rows += 1
        if column_names is None and row_idx == 0:
            _validate_required_columns(list(row.keys()), required)

        if model_name is not None and row.get(model_name_field) != model_name:
            continue
        rows_selected += 1

        row_session_id: str | None = None
        if session_scope == "row":
            raw_sid = row.get(session_id_field)
            if raw_sid is None or str(raw_sid).strip() == "":
                exclusions.missing_or_invalid_session_id += 1
                continue
            row_session_id = str(raw_sid)
            if row_session_id in sessions:
                raise ValueError(
                    f"Duplicate row-level session ID {row_session_id!r} in "
                    f"--session-id-field={session_id_field!r}. Choose a unique "
                    "trajectory identifier column or use --session-scope event."
                )
            sessions[row_session_id] = []

        raw_trajectory = row.get(trajectory_field)
        try:
            events = _decode_trajectory(raw_trajectory)
        except json.JSONDecodeError:
            exclusions.invalid_trajectory_json += 1
            continue
        except TypeError:
            exclusions.non_list_trajectory += 1
            continue

        row_event_sids: set[str] = set()
        for event in events:
            if not isinstance(event, dict):
                exclusions.non_dict_event += 1
                continue

            total_events += 1
            if event_type_field in event:
                saw_event_type_field = True
            ev_type = event.get(event_type_field)
            event_type_counts[str(ev_type)] += 1

            is_sidechain = bool(event.get(sidechain_field, False))
            if is_sidechain:
                sidechain_events_seen += 1

            if not include_all_types and ev_type not in allowed_types:
                exclusions.filtered_out_event_type += 1
                continue

            if exclude_sidechain and is_sidechain:
                exclusions.filtered_out_sidechain += 1
                continue

            if user_content_kind != "all" and ev_type == "user":
                kind = _classify_user_content(event, message_field)
                if kind != user_content_kind:
                    exclusions.filtered_out_user_content += 1
                    continue

            if event_session_id_field in event:
                saw_event_session_id_field = True
                ev_sid_val = event.get(event_session_id_field)
                if ev_sid_val is not None and str(ev_sid_val).strip() != "":
                    row_event_sids.add(str(ev_sid_val))

            if session_scope == "event":
                ev_sid_val = event.get(event_session_id_field)
                if ev_sid_val is None or str(ev_sid_val).strip() == "":
                    exclusions.missing_or_invalid_session_id += 1
                    continue
                target_sid = str(ev_sid_val)
                sessions.setdefault(target_sid, [])
            else:
                assert row_session_id is not None
                target_sid = row_session_id

            if timestamp_field in event:
                saw_timestamp_field = True

            ts_seconds, status = parse_timestamp_to_seconds(
                event.get(timestamp_field),
                timestamp_unit=timestamp_unit,
            )
            if ts_seconds is None:
                if status == "missing":
                    exclusions.missing_timestamp += 1
                else:
                    exclusions.invalid_timestamp += 1
                continue

            detected_units[status or "unknown"] += 1
            sessions[target_sid].append(ts_seconds)

        if len(row_event_sids) > 1:
            rows_with_multiple_event_sids += 1

    if total_events > 0 and not include_all_types and not saw_event_type_field:
        raise ValueError(
            f"Configured --event-type-field={event_type_field!r} was not found "
            "in any trajectory event. Use --event-types all or specify the "
            "correct field."
        )
    if (
        session_scope == "event"
        and total_events > 0
        and not saw_event_session_id_field
    ):
        raise ValueError(
            f"Configured --event-session-id-field={event_session_id_field!r} "
            "was not found in any selected trajectory event."
        )
    if total_events > 0 and not saw_timestamp_field:
        raise ValueError(
            f"Configured --timestamp-field={timestamp_field!r} was not found "
            "in any selected trajectory event."
        )

    if len(detected_units) > 1:
        raise ValueError(
            "Multiple timestamp formats/units detected: "
            f"{dict(detected_units)}. Specify --timestamp-unit explicitly."
        )

    resolved_unit = "seconds"
    return ExtractionResult(
        sessions=sessions,
        exclusions=exclusions,
        detected_timestamp_units=detected_units,
        resolved_unit=resolved_unit,
        total_rows=total_rows,
        rows_selected=rows_selected,
        rows_with_multiple_event_session_ids=rows_with_multiple_event_sids,
        total_events=total_events,
        sidechain_events_seen=sidechain_events_seen,
        event_type_counts=event_type_counts,
    )


def split_session_ids(
    session_ids: Sequence[str],
    *,
    train_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Deterministically split whole sessions into train and eval partitions."""
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError(
            f"train_fraction must be in (0, 1], got {train_fraction}."
        )
    ordered = sorted(session_ids)
    if not ordered:
        raise ValueError("No sessions available to split.")

    rng = random.Random(seed)
    rng.shuffle(ordered)

    if train_fraction == 1.0:
        return ordered, []

    n_total = len(ordered)
    if n_total == 1:
        raise ValueError(
            "Cannot split a single session with train_fraction < 1.0. "
            "Use --train-fraction 1.0."
        )
    n_train = int(round(n_total * train_fraction))
    n_train = max(1, min(n_total - 1, n_train))
    return ordered[:n_train], ordered[n_train:]


def compute_partition_gaps(
    sessions: dict[str, list[float]],
    session_ids: Sequence[str],
    *,
    ordering: str = "timestamp",
) -> PartitionGapStats:
    """Compute positive consecutive inter-turn gaps for a session partition."""
    if ordering not in ("timestamp", "trajectory"):
        raise ValueError(
            f"Unsupported ordering={ordering!r}; expected 'timestamp' or 'trajectory'."
        )

    gaps: list[float] = []
    zero_gaps = 0
    negative_gaps = 0
    invalid_gaps = 0
    out_of_order_raw = 0
    sessions_with_pos = 0

    for sid in session_ids:
        raw_ts = sessions[sid]
        for prev, curr in zip(raw_ts, raw_ts[1:]):
            if math.isfinite(prev) and math.isfinite(curr) and curr < prev:
                out_of_order_raw += 1

        ordered_ts = sorted(raw_ts) if ordering == "timestamp" else raw_ts
        session_has_pos = False
        for prev, curr in zip(ordered_ts, ordered_ts[1:]):
            diff = curr - prev
            if not math.isfinite(diff):
                invalid_gaps += 1
            elif diff == 0.0:
                zero_gaps += 1
            elif diff < 0.0:
                negative_gaps += 1
            else:
                gaps.append(diff)
                session_has_pos = True
        if session_has_pos:
            sessions_with_pos += 1

    return PartitionGapStats(
        num_sessions=len(session_ids),
        sessions_with_positive_gaps=sessions_with_pos,
        num_positive_gaps=len(gaps),
        zero_gaps=zero_gaps,
        negative_gaps=negative_gaps,
        invalid_gaps=invalid_gaps,
        out_of_order_pairs_raw=out_of_order_raw,
        gaps_seconds=gaps,
    )


def fit_lognormal_mle(gaps_seconds: Sequence[float]) -> tuple[float, float]:
    """Return ``(mu, sigma)`` MLE for positive gaps in seconds (ddof=0)."""
    if not gaps_seconds:
        raise ValueError("Cannot fit log-normal parameters on zero valid gaps.")
    arr = np.asarray(gaps_seconds, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("All gaps passed to fit_lognormal_mle must be finite and > 0.")
    log_gaps = np.log(arr)
    mu = float(np.mean(log_gaps))
    sigma = float(np.std(log_gaps, ddof=0))
    return mu, sigma


def lognormal_ks_statistic(
    gaps_seconds: Sequence[float],
    mu: float,
    sigma: float,
) -> float | None:
    """Compute one-sample KS distance against LogNormal(mu, sigma)."""
    if not gaps_seconds or sigma <= 0.0:
        return None
    log_sorted = np.sort(np.log(np.asarray(gaps_seconds, dtype=np.float64)))
    n = len(log_sorted)
    cdf_vals = np.array(
        [_NORMAL.cdf((float(x) - mu) / sigma) for x in log_sorted],
        dtype=np.float64,
    )
    i = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(i / n - cdf_vals))
    d_minus = float(np.max(cdf_vals - (i - 1.0) / n))
    return max(d_plus, d_minus)


def mean_log_likelihood(
    gaps_seconds: Sequence[float],
    mu: float,
    sigma: float,
) -> float | None:
    """Compute mean log-normal log-likelihood per gap."""
    if not gaps_seconds or sigma <= 0.0:
        return None
    log_gaps = np.log(np.asarray(gaps_seconds, dtype=np.float64))
    z = (log_gaps - mu) / sigma
    ll = -log_gaps - math.log(sigma) - 0.5 * math.log(2.0 * math.pi) - 0.5 * (z**2)
    return float(np.mean(ll))


def compute_diagnostics(
    gaps_seconds: Sequence[float],
    mu: float,
    sigma: float,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> dict[str, Any]:
    """Compute empirical and log-normal model diagnostics for a gap sample."""
    arr = np.asarray(gaps_seconds, dtype=np.float64)
    log_arr = np.log(arr)
    emp_pct = {
        f"p{p:g}": float(np.percentile(arr, p)) for p in percentiles
    }
    model_pct = {
        f"p{p:g}": float(math.exp(mu + sigma * _NORMAL.inv_cdf(p / 100.0)))
        for p in percentiles
    }
    model_median = math.exp(mu)
    model_mean = math.exp(mu + 0.5 * sigma * sigma)
    model_var = (math.exp(sigma * sigma) - 1.0) * math.exp(2.0 * mu + sigma * sigma)
    return {
        "empirical_mean_seconds": float(np.mean(arr)),
        "empirical_median_seconds": float(np.median(arr)),
        "empirical_log_mean": float(np.mean(log_arr)),
        "empirical_log_population_std": float(np.std(log_arr, ddof=0)),
        "model_median_seconds": model_median,
        "model_mean_seconds": model_mean,
        "model_std_seconds": math.sqrt(model_var),
        "ks_statistic": lognormal_ks_statistic(gaps_seconds, mu, sigma),
        "mean_log_likelihood": mean_log_likelihood(gaps_seconds, mu, sigma),
        "empirical_percentiles_seconds": emp_pct,
        "model_percentiles_seconds": model_pct,
    }


def resolve_hf_revision_sha(dataset_name: str, revision: str | None) -> str | None:
    """Best-effort resolution of the Hugging Face commit SHA for provenance."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(dataset_name, revision=revision)
        return getattr(info, "sha", None)
    except Exception:
        return None


def run_estimation(
    rows: Iterable[dict[str, Any]],
    *,
    column_names: Sequence[str] | None,
    dataset_name: str,
    revision: str | None,
    resolved_revision_sha: str | None,
    config: str | None,
    split: str,
    trajectory_field: str,
    session_scope: str,
    session_id_field: str,
    event_session_id_field: str,
    timestamp_field: str,
    timestamp_unit: str,
    event_type_field: str,
    event_types: Sequence[str],
    exclude_sidechain: bool,
    sidechain_field: str,
    message_field: str,
    user_content_kind: str,
    model_name: str | None,
    model_name_field: str,
    ordering: str,
    train_fraction: float,
    seed: int,
) -> dict[str, Any]:
    """Run extraction, session-level split, MLE fit, and diagnostics."""
    extraction = extract_session_timestamps(
        rows,
        column_names=column_names,
        trajectory_field=trajectory_field,
        session_scope=session_scope,
        session_id_field=session_id_field,
        event_session_id_field=event_session_id_field,
        timestamp_field=timestamp_field,
        timestamp_unit=timestamp_unit,
        event_type_field=event_type_field,
        event_types=event_types,
        exclude_sidechain=exclude_sidechain,
        sidechain_field=sidechain_field,
        message_field=message_field,
        user_content_kind=user_content_kind,
        model_name=model_name,
        model_name_field=model_name_field,
    )

    train_sids, eval_sids = split_session_ids(
        list(extraction.sessions.keys()),
        train_fraction=train_fraction,
        seed=seed,
    )

    train_stats = compute_partition_gaps(
        extraction.sessions, train_sids, ordering=ordering
    )
    eval_stats = compute_partition_gaps(
        extraction.sessions, eval_sids, ordering=ordering
    )

    extraction.exclusions.zero_gaps = train_stats.zero_gaps + eval_stats.zero_gaps
    extraction.exclusions.negative_gaps = (
        train_stats.negative_gaps + eval_stats.negative_gaps
    )
    extraction.exclusions.invalid_gaps = (
        train_stats.invalid_gaps + eval_stats.invalid_gaps
    )
    extraction.exclusions.out_of_order_pairs_raw = (
        train_stats.out_of_order_pairs_raw + eval_stats.out_of_order_pairs_raw
    )

    mu, sigma = fit_lognormal_mle(train_stats.gaps_seconds)
    train_diag = compute_diagnostics(train_stats.gaps_seconds, mu, sigma)
    eval_diag = (
        compute_diagnostics(eval_stats.gaps_seconds, mu, sigma)
        if eval_stats.gaps_seconds
        else None
    )

    return {
        "dataset": {
            "name": dataset_name,
            "requested_revision": revision or "default (main)",
            "resolved_revision_sha": resolved_revision_sha,
            "config": config or "default",
            "split": split,
            "total_rows": extraction.total_rows,
            "rows_selected": extraction.rows_selected,
            "rows_with_multiple_event_session_ids": (
                extraction.rows_with_multiple_event_session_ids
            ),
            "total_events": extraction.total_events,
            "sidechain_events_seen": extraction.sidechain_events_seen,
            "event_type_counts": dict(sorted(extraction.event_type_counts.items())),
        },
        "fields_and_filters": {
            "trajectory_field": trajectory_field,
            "session_scope": session_scope,
            "session_id_field": (
                session_id_field if session_scope == "row" else event_session_id_field
            ),
            "timestamp_field": timestamp_field,
            "requested_timestamp_unit": timestamp_unit,
            "detected_timestamp_formats": dict(
                sorted(extraction.detected_timestamp_units.items())
            ),
            "resolved_gap_unit": extraction.resolved_unit,
            "event_type_field": event_type_field,
            "event_types": list(event_types),
            "exclude_sidechain": exclude_sidechain,
            "sidechain_field": sidechain_field,
            "user_content_kind": user_content_kind,
            "model_name_filter": model_name,
            "ordering": ordering,
        },
        "split": {
            "unit": "session/trajectory",
            "seed": seed,
            "train_fraction": train_fraction,
        },
        "partitions": {
            "train": {
                "num_sessions": train_stats.num_sessions,
                "sessions_with_positive_gaps": train_stats.sessions_with_positive_gaps,
                "num_positive_gaps": train_stats.num_positive_gaps,
                "zero_gaps_excluded": train_stats.zero_gaps,
                "negative_gaps_excluded": train_stats.negative_gaps,
                "invalid_gaps_excluded": train_stats.invalid_gaps,
                "out_of_order_pairs_raw": train_stats.out_of_order_pairs_raw,
            },
            "eval": {
                "num_sessions": eval_stats.num_sessions,
                "sessions_with_positive_gaps": eval_stats.sessions_with_positive_gaps,
                "num_positive_gaps": eval_stats.num_positive_gaps,
                "zero_gaps_excluded": eval_stats.zero_gaps,
                "negative_gaps_excluded": eval_stats.negative_gaps,
                "invalid_gaps_excluded": eval_stats.invalid_gaps,
                "out_of_order_pairs_raw": eval_stats.out_of_order_pairs_raw,
            },
        },
        "excluded_counts_total": asdict(extraction.exclusions),
        "fit": {
            "distribution": "lognormal",
            "log_base": "e",
            "gap_unit": extraction.resolved_unit,
            "fitted_on": "train",
            "mu": mu,
            "sigma": sigma,
            "sigma_definition": "population_std (ddof=0)",
        },
        "diagnostics": {
            "train": train_diag,
            "eval": eval_diag,
        },
        "reproducibility_note": (
            "Exact reproduction of published values (UniCache.md Section 6.1) "
            "depends on using the same dataset revision, session grouping, "
            "turn/event filtering, timestamp field, ordering, and gap definition."
        ),
    }


def format_report(report: dict[str, Any]) -> str:
    """Format the estimation report as concise human-readable text."""
    ds = report["dataset"]
    ff = report["fields_and_filters"]
    sp = report["split"]
    pt = report["partitions"]
    ex = report["excluded_counts_total"]
    fit = report["fit"]
    tr_diag = report["diagnostics"]["train"]
    ev_diag = report["diagnostics"]["eval"]

    lines = [
        "CC-Bench Inter-Turn Interval Log-Normal MLE Report",
        "==================================================",
        f"Dataset:            {ds['name']}",
        f"Revision:           {ds['requested_revision']}"
        + (
            f" (sha: {ds['resolved_revision_sha']})"
            if ds["resolved_revision_sha"]
            else ""
        ),
        f"Config / Split:     {ds['config']} / {ds['split']}",
        f"Rows (sel / total): {ds['rows_selected']} / {ds['total_rows']}",
        f"Multi-sessionId rows: {ds['rows_with_multiple_event_session_ids']}",
        f"Events seen:        {ds['total_events']} "
        f"(sidechain={ds['sidechain_events_seen']}, "
        f"types={ds['event_type_counts']})",
        "",
        "Fields & Filtering",
        "------------------",
        f"Trajectory field:   {ff['trajectory_field']}",
        f"Session grouping:   scope={ff['session_scope']}, field={ff['session_id_field']}",
        f"Timestamp field:    {ff['timestamp_field']} "
        f"(requested={ff['requested_timestamp_unit']}, "
        f"detected={ff['detected_timestamp_formats']})",
        f"Gap unit:           {ff['resolved_gap_unit']}",
        f"Event types:        {ff['event_types']} (field={ff['event_type_field']})",
        f"Exclude sidechain:  {ff['exclude_sidechain']} (field={ff['sidechain_field']})",
        f"User content kind:  {ff['user_content_kind']}",
        f"Model filter:       {ff['model_name_filter'] or 'none'}",
        f"Turn ordering:      {ff['ordering']}",
        "",
        "Session-Level Split",
        "-------------------",
        f"Seed / train frac:  {sp['seed']} / {sp['train_fraction']}",
        f"Train partition:    {pt['train']['num_sessions']} sessions "
        f"({pt['train']['sessions_with_positive_gaps']} with >=1 positive gap), "
        f"{pt['train']['num_positive_gaps']} positive gaps",
        f"Eval partition:     {pt['eval']['num_sessions']} sessions "
        f"({pt['eval']['sessions_with_positive_gaps']} with >=1 positive gap), "
        f"{pt['eval']['num_positive_gaps']} positive gaps",
        "",
        "Excluded Counts",
        "---------------",
        f"Invalid traj JSON:  {ex['invalid_trajectory_json']} "
        f"(non-list: {ex['non_list_trajectory']}, non-dict event: {ex['non_dict_event']})",
        f"Filtered events:    type={ex['filtered_out_event_type']}, "
        f"sidechain={ex['filtered_out_sidechain']}, "
        f"user_content={ex['filtered_out_user_content']}",
        f"Missing/bad sid:    {ex['missing_or_invalid_session_id']}",
        f"Missing/bad ts:     missing={ex['missing_timestamp']}, "
        f"invalid={ex['invalid_timestamp']}",
        f"Excluded gaps:      zero={ex['zero_gaps']}, negative={ex['negative_gaps']}, "
        f"invalid={ex['invalid_gaps']} "
        f"(raw out-of-order pairs={ex['out_of_order_pairs_raw']})",
        "",
        "Log-Normal MLE (Train Only, natural log of seconds)",
        "---------------------------------------------------",
        f"mu:                 {fit['mu']:.6f}",
        f"sigma (ddof=0):     {fit['sigma']:.6f}",
        f"Model median (s):   {tr_diag['model_median_seconds']:.4f}",
        f"Model mean (s):     {tr_diag['model_mean_seconds']:.4f}",
        f"Empirical med (s):  {tr_diag['empirical_median_seconds']:.4f}",
        f"Empirical mean (s): {tr_diag['empirical_mean_seconds']:.4f}",
    ]
    if tr_diag["ks_statistic"] is not None:
        lines.append(f"Train KS stat:      {tr_diag['ks_statistic']:.6f}")
    if tr_diag["mean_log_likelihood"] is not None:
        lines.append(f"Train mean log-lik: {tr_diag['mean_log_likelihood']:.6f}")

    lines.extend(["", "Percentiles (seconds): train empirical vs. model"])
    for key in tr_diag["empirical_percentiles_seconds"]:
        emp = tr_diag["empirical_percentiles_seconds"][key]
        mod = tr_diag["model_percentiles_seconds"][key]
        lines.append(f"  {key:>4s}: empirical={emp:9.3f}  model={mod:9.3f}")

    if ev_diag is not None:
        lines.extend(
            [
                "",
                "Held-Out Eval Diagnostics (evaluated against train fit)",
                "-------------------------------------------------------",
                f"Eval log mean/std:  {ev_diag['empirical_log_mean']:.6f} / "
                f"{ev_diag['empirical_log_population_std']:.6f}",
                f"Eval emp med (s):   {ev_diag['empirical_median_seconds']:.4f}",
            ]
        )
        if ev_diag["ks_statistic"] is not None:
            lines.append(f"Eval KS stat:       {ev_diag['ks_statistic']:.6f}")
        if ev_diag["mean_log_likelihood"] is not None:
            lines.append(
                f"Eval mean log-lik:  {ev_diag['mean_log_likelihood']:.6f}"
            )
        lines.append("Eval empirical percentiles (seconds):")
        for key in ("p50", "p80", "p90", "p95", "p99"):
            if key in ev_diag["empirical_percentiles_seconds"]:
                emp = ev_diag["empirical_percentiles_seconds"][key]
                mod = ev_diag["model_percentiles_seconds"][key]
                lines.append(f"  {key:>4s}: empirical={emp:9.3f}  model={mod:9.3f}")

    lines.extend(["", f"Note: {report['reproducibility_note']}"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Estimate log-normal MLE parameters (mu, sigma) of CC-Bench "
            "inter-turn intervals from Hugging Face."
        )
    )
    parser.add_argument(
        "--dataset-name",
        default=DEFAULT_DATASET_NAME,
        help=f"Hugging Face dataset ID (default: {DEFAULT_DATASET_NAME}).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional dataset revision (branch, tag, or commit SHA, e.g. v1.0 or v1.1).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional dataset config name (default: dataset default).",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help=f"Dataset split to load (default: {DEFAULT_SPLIT}).",
    )
    parser.add_argument(
        "--trajectory-field",
        default=DEFAULT_TRAJECTORY_FIELD,
        help=f"Column containing the trajectory event list (default: {DEFAULT_TRAJECTORY_FIELD}).",
    )
    parser.add_argument(
        "--session-scope",
        choices=("row", "event"),
        default="row",
        help=(
            "How to group turns into sessions: 'row' uses a row-level column "
            "(default), 'event' uses a field inside each event dict."
        ),
    )
    parser.add_argument(
        "--session-id-field",
        default=DEFAULT_SESSION_ID_FIELD,
        help=f"Row-level session ID column when --session-scope=row (default: {DEFAULT_SESSION_ID_FIELD}).",
    )
    parser.add_argument(
        "--event-session-id-field",
        default=DEFAULT_EVENT_SESSION_ID_FIELD,
        help=(
            "Event-level session ID field when --session-scope=event "
            f"(default: {DEFAULT_EVENT_SESSION_ID_FIELD})."
        ),
    )
    parser.add_argument(
        "--timestamp-field",
        default=DEFAULT_TIMESTAMP_FIELD,
        help=f"Timestamp field inside each event dict (default: {DEFAULT_TIMESTAMP_FIELD}).",
    )
    parser.add_argument(
        "--timestamp-unit",
        choices=("auto", "iso8601", "s", "ms", "us", "ns"),
        default="auto",
        help=(
            "Timestamp format/unit. 'auto' parses timezone-aware ISO-8601 "
            "strings and fails on ambiguous numeric epochs (default: auto)."
        ),
    )
    parser.add_argument(
        "--event-type-field",
        default=DEFAULT_EVENT_TYPE_FIELD,
        help=f"Event type field inside each event dict (default: {DEFAULT_EVENT_TYPE_FIELD}).",
    )
    parser.add_argument(
        "--event-types",
        nargs="+",
        default=list(DEFAULT_EVENT_TYPES),
        help=(
            "Event types counted as turns, or 'all' (default: user). "
            "Note: CC-Bench Claude Code trajectories contain user, assistant, "
            "system, and summary events."
        ),
    )
    parser.add_argument(
        "--exclude-sidechain",
        action="store_true",
        help="Exclude events where the sidechain flag is truthy.",
    )
    parser.add_argument(
        "--sidechain-field",
        default=DEFAULT_SIDECHAIN_FIELD,
        help=f"Sidechain boolean field in events (default: {DEFAULT_SIDECHAIN_FIELD}).",
    )
    parser.add_argument(
        "--message-field",
        default=DEFAULT_MESSAGE_FIELD,
        help=f"Message dict field in events (default: {DEFAULT_MESSAGE_FIELD}).",
    )
    parser.add_argument(
        "--user-content-kind",
        choices=("all", "prompt", "tool_result"),
        default="all",
        help="Optional filter for user event content kind (default: all).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional filter to keep only rows matching this model_name.",
    )
    parser.add_argument(
        "--model-name-field",
        default="model_name",
        help="Column used by --model-name filter (default: model_name).",
    )
    parser.add_argument(
        "--ordering",
        choices=("timestamp", "trajectory"),
        default="timestamp",
        help=(
            "Order events within each session by parsed timestamp (default) "
            "or preserve raw trajectory list order."
        ),
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.8,
        help="Fraction of whole sessions assigned to the training partition (default: 0.8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for whole-session train/eval split (default: 42).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the full JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        print(
            "Error: the 'datasets' library is required. Install with "
            "'pip install datasets numpy'.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    load_kwargs: dict[str, Any] = {"split": args.split}
    if args.config is not None:
        load_kwargs["name"] = args.config
    if args.revision is not None:
        load_kwargs["revision"] = args.revision

    dataset = load_dataset(args.dataset_name, **load_kwargs)
    resolved_sha = resolve_hf_revision_sha(args.dataset_name, args.revision)

    report = run_estimation(
        dataset,
        column_names=list(dataset.column_names),
        dataset_name=args.dataset_name,
        revision=args.revision,
        resolved_revision_sha=resolved_sha,
        config=args.config,
        split=args.split,
        trajectory_field=args.trajectory_field,
        session_scope=args.session_scope,
        session_id_field=args.session_id_field,
        event_session_id_field=args.event_session_id_field,
        timestamp_field=args.timestamp_field,
        timestamp_unit=args.timestamp_unit,
        event_type_field=args.event_type_field,
        event_types=args.event_types,
        exclude_sidechain=args.exclude_sidechain,
        sidechain_field=args.sidechain_field,
        message_field=args.message_field,
        user_content_kind=args.user_content_kind,
        model_name=args.model_name,
        model_name_field=args.model_name_field,
        ordering=args.ordering,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )

    print(format_report(report))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nSaved JSON report to: {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
