# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for TaskData/CC-Bench/prepare_cc_bench_data.py."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_PATH = REPO_ROOT / "TaskData" / "CC-Bench" / "prepare_cc_bench_data.py"

spec = importlib.util.spec_from_file_location(
    "prepare_cc_bench_data", CONVERTER_PATH
)
assert spec is not None and spec.loader is not None
converter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = converter
spec.loader.exec_module(converter)


def _make_row(
    row_id: int,
    task_id: int,
    model_name: str,
    events: list[dict],
) -> dict:
    return {
        "id": row_id,
        "task_id": task_id,
        "model_name": model_name,
        "trajectory": json.dumps(events),
    }


def _parser_conv_key(conv_key: str) -> tuple[str, int]:
    """Mirror OutputSimulator.parser_conv_key without importing vLLM."""
    id_part, turn_str = conv_key.rsplit("_turn_", 1)
    return id_part.removeprefix("id_"), int(turn_str)


class CCBenchConverterTests(unittest.TestCase):
    def test_serialization_and_event_filtering(self):
        events = [
            {"type": "summary", "summary": "ignored summary"},
            {"type": "system", "subtype": "compact_boundary", "content": "ignored"},
            {
                "type": "assistant",
                "message": {"role": "assistant", "content": "leading assistant"},
            },
            {
                "type": "user",
                "isSidechain": True,
                "message": {"role": "user", "content": "sidechain msg"},
            },
            {
                "type": "user",
                "isMeta": True,
                "message": {"role": "user", "content": "meta notice"},
            },
            {
                "type": "user",
                "message": {"role": "user", "content": "Build a tic-tac-toe game."},
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "secret chain"},
                        {"type": "text", "text": "Let me write the file."},
                    ],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "Write",
                            "input": {"path": "app.js"},
                        }
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": [{"type": "text", "text": "ok"}],
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "isApiErrorMessage": True,
                "message": {"role": "assistant", "content": "api error"},
            },
            {
                "type": "assistant",
                "message": {"role": "assistant", "content": "Done!"},
            },
            {
                "type": "user",
                "message": {"role": "user", "content": "trailing unpaired user"},
            },
        ]
        entries, meta = converter.convert_rows(
            [_make_row(1, 10, "ModelA", events)]
        )
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertTrue(entry["id"].startswith("alfred_ccbench_"))
        self.assertNotIn("_turn_", entry["id"])
        self.assertEqual(
            _parser_conv_key(f"id_{entry['id']}_turn_1"), (entry["id"], 1)
        )

        convs = entry["conversations"]
        self.assertEqual(len(convs), 4)
        self.assertEqual([c["from"] for c in convs], ["user", "assistant", "user", "assistant"])
        self.assertEqual(convs[0]["value"], "Build a tic-tac-toe game.")
        self.assertNotIn("secret chain", convs[1]["value"])
        self.assertIn("Let me write the file.", convs[1]["value"])
        self.assertIn("[tool_use name=Write id=call_1]", convs[1]["value"])
        self.assertIn("[tool_result tool_use_id=call_1 is_error=False]", convs[2]["value"])
        self.assertIn("ok", convs[2]["value"])
        self.assertEqual(convs[3]["value"], "Done!")

        self.assertEqual(meta["timing_mode"], "synthetic")
        self.assertTrue(meta["agentic_routing_compatible"])
        stats = meta["stats"]
        self.assertEqual(stats["skipped_event_type"], 2)
        self.assertEqual(stats["skipped_sidechain"], 1)
        self.assertEqual(stats["skipped_meta"], 1)
        self.assertEqual(stats["skipped_api_error"], 1)
        self.assertEqual(stats["skipped_thinking_blocks"], 1)
        self.assertEqual(stats["dropped_leading_assistant"], 1)
        self.assertEqual(stats["dropped_trailing_user"], 1)
        self.assertEqual(stats["merged_same_role_events"], 1)
        self.assertEqual(stats["emitted_turns"], 2)

    def test_task_level_split_isolates_model_variants(self):
        rows = []
        rid = 1
        for tid in range(1, 6):
            for model in ("ModelA", "ModelB"):
                rows.append(
                    _make_row(
                        rid,
                        tid,
                        model,
                        [
                            {"type": "user", "message": {"content": f"q{tid}"}},
                            {"type": "assistant", "message": {"content": f"a{tid}"}},
                        ],
                    )
                )
                rid += 1

        train_entries, train_meta = converter.convert_rows(
            rows, task_split="train", train_fraction=0.6, split_seed=7
        )
        test_entries, test_meta = converter.convert_rows(
            list(reversed(rows)), task_split="test", train_fraction=0.6, split_seed=7
        )
        train_tids = set(train_meta["task_split"]["selected_task_ids"])
        test_tids = set(test_meta["task_split"]["selected_task_ids"])
        self.assertEqual(len(train_tids), 3)
        self.assertEqual(len(test_tids), 2)
        self.assertTrue(train_tids.isdisjoint(test_tids))
        # Both model variants stay together per task
        self.assertEqual(len(train_entries), 6)
        self.assertEqual(len(test_entries), 4)

    def test_event_session_scope_and_timestamp_ordering(self):
        rows = [
            _make_row(
                9,
                3,
                "ModelX",
                [
                    {
                        "type": "assistant",
                        "sessionId": "sid-1",
                        "timestamp": "2025-09-25T02:00:05Z",
                        "message": {"content": "later reply"},
                    },
                    {
                        "type": "user",
                        "sessionId": "sid-1",
                        "timestamp": "2025-09-25T02:00:01Z",
                        "message": {"content": "first prompt"},
                    },
                    {
                        "type": "user",
                        "sessionId": "sid-2",
                        "timestamp": "2025-09-25T02:01:00Z",
                        "message": {"content": "second session prompt"},
                    },
                    {
                        "type": "assistant",
                        "sessionId": "sid-2",
                        "timestamp": "2025-09-25T02:01:03Z",
                        "message": {"content": "second session reply"},
                    },
                ],
            )
        ]
        entries, meta = converter.convert_rows(
            rows, session_scope="event", ordering="timestamp"
        )
        self.assertEqual(len(entries), 2)
        self.assertEqual(meta["stats"]["rows_with_multiple_event_session_ids"], 1)
        self.assertEqual(meta["stats"]["out_of_order_events_raw"], 1)
        self.assertEqual(entries[0]["conversations"][0]["value"], "first prompt")
        self.assertEqual(entries[0]["conversations"][1]["value"], "later reply")

    def test_validation_rejects_bad_prefix_missing_columns_and_dup_ids(self):
        row = _make_row(
            1,
            1,
            "M",
            [
                {"type": "user", "message": {"content": "hi"}},
                {"type": "assistant", "message": {"content": "hello"}},
            ],
        )
        with self.assertRaisesRegex(ValueError, "_turn_"):
            converter.convert_rows([row], session_id_prefix="alfred_turn_")
        with self.assertRaisesRegex(ValueError, "missing required column"):
            converter.convert_rows([{"id": 1}], column_names=["id"])
        with self.assertRaisesRegex(ValueError, "Duplicate row-level session ID"):
            converter.convert_rows([row, row])

    def test_data_parser_compatibility_with_fake_tokenizer(self):
        data_parser_path = REPO_ROOT / "vllm" / "simulator" / "data_parser.py"
        # Extract only pure logic check matching prepare_session_data's contract
        entries, _ = converter.convert_rows(
            [
                _make_row(
                    5,
                    2,
                    "ModelA",
                    [
                        {"type": "user", "message": {"content": "p1"}},
                        {"type": "assistant", "message": {"content": "r1"}},
                        {"type": "user", "message": {"content": "p2"}},
                        {"type": "assistant", "message": {"content": "r2"}},
                    ],
                )
            ]
        )
        self.assertTrue(data_parser_path.exists())
        convs = entries[0]["conversations"]
        self.assertEqual(len(convs) % 2, 0)
        num_turns = len(convs) // 2
        for i in range(1, num_turns + 1):
            self.assertEqual(convs[: 2 * i - 1][-1]["from"], "user")
            self.assertEqual(convs[2 * i - 1]["from"], "assistant")
            self.assertIsInstance(convs[2 * i - 1]["value"], str)

    def test_compaction_splits_history_for_both_boundary_and_legacy_summary(self):
        events = [
            {"type": "user", "timestamp": "2025-09-25T10:00:00Z", "message": {"content": "old u1"}},
            {"type": "assistant", "timestamp": "2025-09-25T10:00:05Z", "message": {"id": "m1", "content": "old a1"}},
            {
                "type": "system",
                "subtype": "compact_boundary",
                "timestamp": "2025-09-25T10:01:00Z",
                "logicalParentUuid": "prev",
                "compactMetadata": {"trigger": "auto", "preTokens": 156012},
            },
            {
                "type": "user",
                "isCompactSummary": True,
                "timestamp": "2025-09-25T10:01:00.001Z",
                "message": {"content": "summary 1"},
            },
            {"type": "assistant", "timestamp": "2025-09-25T10:01:10Z", "message": {"id": "m2", "content": "post a1"}},
            # Legacy Claude Code format: isCompactSummary without compact_boundary
            {
                "type": "user",
                "isCompactSummary": True,
                "timestamp": "2025-09-25T10:05:00Z",
                "message": {"content": "summary 2"},
            },
            {"type": "assistant", "timestamp": "2025-09-25T10:05:05Z", "message": {"id": "m3", "content": "post a2"}},
        ]
        entries, meta = converter.convert_rows(
            [_make_row(68, 12, "ModelA", events)],
            compaction_mode="split",
        )
        self.assertEqual(len(entries), 3)
        self.assertTrue(entries[0]["id"].endswith("_seg0"))
        self.assertTrue(entries[1]["id"].endswith("_seg1"))
        self.assertTrue(entries[2]["id"].endswith("_seg2"))
        # Each compacted segment replaces rather than retains prior history
        self.assertEqual(entries[0]["conversations"][0]["value"], "old u1")
        self.assertEqual(entries[1]["conversations"][0]["value"], "summary 1")
        self.assertEqual(entries[2]["conversations"][0]["value"], "summary 2")
        self.assertEqual(meta["stats"]["compaction_boundaries_seen"], 1)
        self.assertEqual(meta["stats"]["compact_summaries_seen"], 2)
        self.assertEqual(meta["stats"]["sessions_split_by_compaction"], 1)
        self.assertEqual(meta["stats"]["compaction_segments_emitted"], 3)
        self.assertEqual(len(meta["compaction"]["lineage"]), 3)
        self.assertFalse(meta["relative_timeline"]["replay_enabled"])
        seg1_events = meta["relative_timeline"]["sessions"][entries[1]["id"]]["events"]
        self.assertEqual(seg1_events[0]["offset_s"], 0.0)
        self.assertEqual(seg1_events[0]["kind"], "compact_summary")
        self.assertAlmostEqual(seg1_events[1]["offset_s"], 9.999, places=3)

    def test_deterministic_nested_task_subset_selection(self):
        rows = [
            _make_row(
                i,
                i,
                "ModelA",
                [
                    {"type": "user", "message": {"content": f"q{i}"}},
                    {"type": "assistant", "message": {"content": f"a{i}"}},
                ],
            )
            for i in range(1, 11)
        ]
        _, meta_primary = converter.convert_rows(
            rows,
            task_split="test",
            train_fraction=0.4,
            split_seed=42,
            task_subset_size=4,
            task_subset_seed=42,
        )
        _, meta_small = converter.convert_rows(
            rows,
            task_split="test",
            train_fraction=0.4,
            split_seed=42,
            task_subset_size=2,
            task_subset_seed=42,
        )
        self.assertEqual(
            meta_small["task_split"]["selected_task_ids"],
            meta_primary["task_split"]["selected_task_ids"][:2],
        )


if __name__ == "__main__":
    unittest.main()
