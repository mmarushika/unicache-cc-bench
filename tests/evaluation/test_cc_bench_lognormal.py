# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for TaskData/CC-Bench/estimate_inter_turn_lognormal.py."""

import importlib.util
import json
import math
import unittest
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "TaskData"
    / "CC-Bench"
    / "estimate_inter_turn_lognormal.py"
)

spec = importlib.util.spec_from_file_location(
    "estimate_inter_turn_lognormal", SCRIPT_PATH
)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
import sys

sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def _make_row(
    row_id: int,
    events: list[dict],
    model_name: str = "TestModel",
) -> dict:
    return {
        "id": row_id,
        "task_id": row_id,
        "model_name": model_name,
        "trajectory": json.dumps(events),
    }


class CCBenchLogNormalTests(unittest.TestCase):
    def test_parse_timestamp_formats_and_ambiguous_numeric_rejection(self):
        sec_z, kind_z = mod.parse_timestamp_to_seconds("2025-09-25T01:58:00.500Z")
        sec_off, kind_off = mod.parse_timestamp_to_seconds(
            "2025-09-25T01:58:00.500+00:00"
        )
        self.assertEqual(kind_z, "iso8601")
        self.assertEqual(kind_off, "iso8601")
        self.assertAlmostEqual(sec_z, sec_off, places=6)

        sec_ms, kind_ms = mod.parse_timestamp_to_seconds(2500, timestamp_unit="ms")
        self.assertEqual(kind_ms, "ms")
        self.assertAlmostEqual(sec_ms, 2.5, places=6)

        # Missing / invalid / naive ISO
        self.assertEqual(mod.parse_timestamp_to_seconds(None), (None, "missing"))
        self.assertEqual(mod.parse_timestamp_to_seconds(""), (None, "missing"))
        self.assertEqual(
            mod.parse_timestamp_to_seconds("2025-09-25T01:58:00"),
            (None, "invalid"),
        )
        self.assertEqual(
            mod.parse_timestamp_to_seconds(True, timestamp_unit="s"),
            (None, "invalid"),
        )

        # Numeric epoch with auto unit must fail rather than guess
        with self.assertRaises(ValueError):
            mod.parse_timestamp_to_seconds(1758765480, timestamp_unit="auto")

    def test_missing_columns_and_duplicate_row_session_ids_fail(self):
        rows = [{"wrong_col": 1, "trajectory": "[]"}]
        with self.assertRaisesRegex(ValueError, "missing required"):
            mod.extract_session_timestamps(rows, column_names=["wrong_col", "trajectory"])

        dup_rows = [
            _make_row(
                1,
                [{"type": "user", "timestamp": "2025-01-01T00:00:00Z"}],
            ),
            _make_row(
                1,
                [{"type": "user", "timestamp": "2025-01-01T00:00:10Z"}],
            ),
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate row-level session ID"):
            mod.extract_session_timestamps(
                dup_rows, column_names=["id", "trajectory"]
            )

    def test_whole_session_split_is_deterministic_and_disjoint(self):
        sids = [f"s{i}" for i in range(10)]
        tr1, ev1 = mod.split_session_ids(sids, train_fraction=0.7, seed=123)
        tr2, ev2 = mod.split_session_ids(list(reversed(sids)), train_fraction=0.7, seed=123)
        self.assertEqual(tr1, tr2)
        self.assertEqual(ev1, ev2)
        self.assertEqual(len(tr1), 7)
        self.assertEqual(len(ev1), 3)
        self.assertTrue(set(tr1).isdisjoint(set(ev1)))

    def test_gap_exclusions_and_mle_fit_on_train_only(self):
        # 2 sessions:
        #   session 1 -> timestamps [0, 0, 2, 10] in raw order [0, 2, 0, 10]
        #   session 2 -> timestamps [100, 1000] (gap 900; must NOT affect fit if in eval)
        rows = [
            _make_row(
                1,
                [
                    {"type": "user", "sessionId": "a", "timestamp": "2025-01-01T00:00:00Z"},
                    {"type": "assistant", "sessionId": "a", "timestamp": "2025-01-01T00:00:01Z"},
                    {"type": "user", "sessionId": "a", "timestamp": "2025-01-01T00:00:02Z"},
                    {"type": "user", "sessionId": "a", "timestamp": "2025-01-01T00:00:00Z"},
                    {"type": "user", "sessionId": "a", "timestamp": None},
                    {"type": "user", "sessionId": "a", "timestamp": "bad-ts"},
                    {"type": "user", "sessionId": "a", "timestamp": "2025-01-01T00:00:10Z"},
                ],
            ),
            _make_row(
                2,
                [
                    {"type": "user", "sessionId": "b", "timestamp": "2025-01-01T00:01:40Z"},
                    {"type": "user", "sessionId": "b", "timestamp": "2025-01-01T00:16:40Z"},
                ],
            ),
        ]

        # Test trajectory ordering exclusions (negative gap counted & excluded)
        res = mod.extract_session_timestamps(rows, column_names=["id", "trajectory"])
        stats_raw = mod.compute_partition_gaps(
            res.sessions, ["1"], ordering="trajectory"
        )
        self.assertEqual(stats_raw.gaps_seconds, [2.0, 10.0])
        self.assertEqual(stats_raw.negative_gaps, 1)
        self.assertEqual(stats_raw.zero_gaps, 0)
        self.assertEqual(stats_raw.out_of_order_pairs_raw, 1)
        self.assertEqual(res.exclusions.missing_timestamp, 1)
        self.assertEqual(res.exclusions.invalid_timestamp, 1)
        self.assertEqual(res.exclusions.filtered_out_event_type, 1)

        # Test timestamp ordering exclusions (zero gap counted & excluded)
        stats_ts = mod.compute_partition_gaps(
            res.sessions, ["1"], ordering="timestamp"
        )
        self.assertEqual(stats_ts.gaps_seconds, [2.0, 8.0])
        self.assertEqual(stats_ts.zero_gaps, 1)
        self.assertEqual(stats_ts.negative_gaps, 0)

        # Exact MLE check (ddof=0) on train-only session
        report = mod.run_estimation(
            rows,
            column_names=["id", "trajectory"],
            dataset_name="synthetic",
            revision=None,
            resolved_revision_sha=None,
            config=None,
            split="train",
            trajectory_field="trajectory",
            session_scope="row",
            session_id_field="id",
            event_session_id_field="sessionId",
            timestamp_field="timestamp",
            timestamp_unit="auto",
            event_type_field="type",
            event_types=("user",),
            exclude_sidechain=False,
            sidechain_field="isSidechain",
            message_field="message",
            user_content_kind="all",
            model_name=None,
            model_name_field="model_name",
            ordering="timestamp",
            train_fraction=0.5,
            seed=0,
        )
        tr_sids, ev_sids = mod.split_session_ids(["1", "2"], train_fraction=0.5, seed=0)
        expected_gaps = [2.0, 8.0] if tr_sids == ["1"] else [900.0]
        expected_logs = [math.log(g) for g in expected_gaps]
        expected_mu = sum(expected_logs) / len(expected_logs)
        expected_sigma = math.sqrt(
            sum((x - expected_mu) ** 2 for x in expected_logs) / len(expected_logs)
        )
        self.assertAlmostEqual(report["fit"]["mu"], expected_mu, places=10)
        self.assertAlmostEqual(report["fit"]["sigma"], expected_sigma, places=10)
        self.assertEqual(report["partitions"]["train"]["num_sessions"], 1)
        self.assertEqual(report["partitions"]["eval"]["num_sessions"], 1)
        self.assertNotEqual(ev_sids, tr_sids)

    def test_event_session_scope_and_sidechain_filter(self):
        rows = [
            _make_row(
                1,
                [
                    {
                        "type": "user",
                        "sessionId": "s1",
                        "isSidechain": False,
                        "timestamp": "2025-01-01T00:00:00Z",
                    },
                    {
                        "type": "user",
                        "sessionId": "s1",
                        "isSidechain": True,
                        "timestamp": "2025-01-01T00:00:01Z",
                    },
                    {
                        "type": "user",
                        "sessionId": "s2",
                        "isSidechain": False,
                        "timestamp": "2025-01-01T00:00:05Z",
                    },
                    {
                        "type": "user",
                        "sessionId": "s2",
                        "isSidechain": False,
                        "timestamp": "2025-01-01T00:00:09Z",
                    },
                ],
            )
        ]
        res = mod.extract_session_timestamps(
            rows,
            column_names=["id", "trajectory"],
            session_scope="event",
            exclude_sidechain=True,
        )
        self.assertEqual(sorted(res.sessions.keys()), ["s1", "s2"])
        self.assertEqual(len(res.sessions["s1"]), 1)
        self.assertEqual(len(res.sessions["s2"]), 2)
        self.assertEqual(res.exclusions.filtered_out_sidechain, 1)
        self.assertEqual(res.rows_with_multiple_event_session_ids, 1)


if __name__ == "__main__":
    unittest.main()
