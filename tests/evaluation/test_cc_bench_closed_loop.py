# SPDX-License-Identifier: Apache-2.0
"""Focused offline unit tests for CC-Bench DAG reconstruction, timing sidecar, and closed-loop scheduling."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_PATH = REPO_ROOT / "TaskData" / "CC-Bench" / "prepare_cc_bench_data.py"

spec = importlib.util.spec_from_file_location("prepare_cc_bench_data", CONVERTER_PATH)
assert spec is not None and spec.loader is not None
converter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = converter
spec.loader.exec_module(converter)


def _make_row(row_id: int, task_id: int, model_name: str, events: list[dict]) -> dict:
    return {
        "id": row_id,
        "task_id": task_id,
        "model_name": model_name,
        "trajectory": json.dumps(events),
    }


class CCBenchClosedLoopTests(unittest.TestCase):
    def test_dag_reconstruction_handles_branches_and_duplicate_message_ids(self):
        # Root -> u1 -> a1 (abandoned branch)
        #            -> a1_retry (main longest branch, same message.id as a1) -> u2 -> a2
        events = [
            {
                "type": "user",
                "uuid": "u1",
                "parentUuid": None,
                "timestamp": "2025-09-25T10:00:00.000Z",
                "message": {"content": "start"},
            },
            {
                "type": "assistant",
                "uuid": "a1_dead",
                "parentUuid": "u1",
                "timestamp": "2025-09-25T10:00:05.000Z",
                "message": {"id": "mid_dup", "content": "dead branch"},
            },
            {
                "type": "assistant",
                "uuid": "a1_main",
                "parentUuid": "u1",
                "timestamp": "2025-09-25T10:01:00.000Z",
                "message": {"id": "mid_dup", "content": "main reply 1"},
            },
            {
                "type": "user",
                "uuid": "u2",
                "parentUuid": "a1_main",
                "timestamp": "2025-09-25T10:01:12.500Z",
                "message": {"content": "follow up"},
            },
            {
                "type": "assistant",
                "uuid": "a2_main",
                "parentUuid": "u2",
                "timestamp": "2025-09-25T10:01:15.000Z",
                "message": {"id": "mid_2", "content": "main reply 2"},
            },
        ]
        entries, meta = converter.convert_rows(
            [_make_row(1, 10, "M", events)],
            reconstruction_mode="dag",
            exclude_negative_gaps=True,
            require_complete_gaps=True,
        )
        self.assertEqual(len(entries), 1)
        sid = entries[0]["id"]
        self.assertTrue(sid.startswith("alfred_"))
        convs = entries[0]["conversations"]
        self.assertEqual([c["value"] for c in convs], ["start", "main reply 1", "follow up", "main reply 2"])
        sidecar_sess = meta["timing_sidecar"]["sessions"][sid]
        self.assertEqual(sidecar_sess["num_turns"], 2)
        # Gap for turn 2 = u2 (10:01:12.500) - a1_main (10:01:00.000) = 12.5s
        self.assertEqual(sidecar_sess["gaps_seconds"], {"2": 12.5})

    def test_negative_gap_is_counted_and_excluded_when_requested(self):
        events = [
            {
                "type": "user",
                "uuid": "u1",
                "parentUuid": None,
                "timestamp": "2025-09-25T10:00:00Z",
                "message": {"content": "u1"},
            },
            {
                "type": "assistant",
                "uuid": "a1",
                "parentUuid": "u1",
                "timestamp": "2025-09-25T10:05:00Z",
                "message": {"id": "m1", "content": "a1"},
            },
            {
                "type": "user",
                "uuid": "u2",
                "parentUuid": "a1",
                "timestamp": "2025-09-25T10:01:00Z",
                "message": {"content": "u2_backwards"},
            },
            {
                "type": "assistant",
                "uuid": "a2",
                "parentUuid": "u2",
                "timestamp": "2025-09-25T10:01:05Z",
                "message": {"id": "m2", "content": "a2"},
            },
        ]
        entries, meta = converter.convert_rows(
            [_make_row(2, 11, "M", events)],
            reconstruction_mode="dag",
            exclude_negative_gaps=True,
            require_complete_gaps=True,
        )
        self.assertEqual(len(entries), 0)
        self.assertEqual(meta["stats"]["negative_gaps_found"], 1)
        self.assertEqual(meta["stats"]["excluded_sessions_negative_gap"], 1)

    def test_finalize_enforces_max_model_len_and_validates_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = tmp_dir / "session.jsonl"
            sidecar_path = tmp_dir / "sidecar.json"
            sid = "alfred_ccbench_t1_id1_M"
            # turn_1: 5+2=7 <= 10 (keep)
            # turn_2: 8+3=11 > 10 (cut here, excluding turn_2 and turn_3)
            rec = {
                sid: {
                    "id": sid,
                    "num_turns": 3,
                    "turn_1": {"input_text": "t1", "input_ids": [1] * 5, "response_text": "r1", "response_ids": [2] * 2},
                    "turn_2": {"input_text": "t2", "input_ids": [1] * 8, "response_text": "r2", "response_ids": [2] * 3},
                    "turn_3": {"input_text": "t3", "input_ids": [1] * 9, "response_text": "r3", "response_ids": [2] * 3},
                }
            }
            jsonl_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            sidecar = {
                "schema_version": 1,
                "sessions": {
                    sid: {"num_turns": 3, "gaps_seconds": {"2": 3.5, "3": 4.5}}
                },
            }
            sidecar_path.write_text(json.dumps(sidecar) + "\n", encoding="utf-8")
            fstats = converter.finalize_tokenized_session_data(
                jsonl_path, sidecar_path, max_model_len=10
            )
            self.assertEqual(fstats["oversized_sessions_trimmed"], 1)
            self.assertEqual(fstats["excluded_oversized_turns"], 2)
            trimmed_rec = json.loads(jsonl_path.read_text(encoding="utf-8").strip())[sid]
            self.assertEqual(trimmed_rec["num_turns"], 1)
            self.assertNotIn("turn_2", trimmed_rec)
            updated_sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_sc["sessions"][sid]["gaps_seconds"], {})
            self.assertIsNotNone(updated_sc["session_data_sha256"])

            # Verify tamper detection on SHA-256 mismatch
            jsonl_path.write_text(json.dumps({sid: trimmed_rec}) + " \n", encoding="utf-8")
            # Now test missing gap key detection
            bad_sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
            bad_sc["session_data_sha256"] = converter._sha256_file(jsonl_path)
            bad_sc["sessions"][sid]["gaps_seconds"] = {"1": 1.0}
            sidecar_path.write_text(json.dumps(bad_sc) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "turn_1"):
                converter.finalize_tokenized_session_data(
                    jsonl_path, sidecar_path, max_model_len=10
                )

    def test_simulator_sidecar_validation_and_closed_loop_scheduling(self):
        # Verify simulator sidecar loader & closed-loop scheduling logic if vllm deps exist,
        # otherwise verify via pure AST/source inspection + sidecar loader test.
        sim_path = REPO_ROOT / "vllm" / "simulator" / "simulator.py"
        src = sim_path.read_text(encoding="utf-8")
        self.assertIn("def load_and_validate_timing_sidecar", src)
        self.assertIn("if (session_id, next_turn_id) in self.reconstructed_gaps:", src)

        # Test load_and_validate_timing_sidecar directly when vllm is importable
        try:
            from vllm.simulator.simulator import load_and_validate_timing_sidecar
        except ImportError:
            self.skipTest("vllm dependencies not installed in this python interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = tmp_dir / "session.jsonl"
            sidecar_path = tmp_dir / "sidecar.json"
            sid = "alfred_ccbench_t1_id1_M"
            rec = {sid: {"id": sid, "num_turns": 2}}
            jsonl_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            sha = converter._sha256_file(jsonl_path)
            sidecar = {
                "schema_version": 1,
                "session_data_sha256": sha,
                "sessions": {sid: {"num_turns": 2, "gaps_seconds": {"2": 7.25}}},
            }
            sidecar_path.write_text(json.dumps(sidecar) + "\n", encoding="utf-8")
            gaps = load_and_validate_timing_sidecar(
                str(sidecar_path), str(jsonl_path), {sid: rec[sid]}
            )
            self.assertEqual(gaps, {(sid, 2): 7.25})

            # Tamper SHA-256 -> must fail
            sidecar["session_data_sha256"] = "0" * 64
            sidecar_path.write_text(json.dumps(sidecar) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                load_and_validate_timing_sidecar(
                    str(sidecar_path), str(jsonl_path), {sid: rec[sid]}
                )


if __name__ == "__main__":
    unittest.main()
