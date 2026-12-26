import json
import tempfile
import unittest
from pathlib import Path

from evaluation.tests.hybrid_test1_baseline.init import (
    REPO_ROOT,
    inspect_session_file,
    load_config,
    manifest_path,
    model_files_are_available,
    prepare_missing,
    validate_config,
)

from evaluation.tests.hybrid_test1_baseline.run import normalized_metrics
from evaluation.tests.hybrid_test1_baseline.run import validate_run_id


class EvaluationSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()

    def test_baseline_config_is_fixed(self):
        self.assertEqual(self.config["simulator"]["block_size"], 16)
        self.assertEqual(
            self.config["simulator"]["eviction_policy"],
            "SimpleHYBRID",
        )
        self.assertEqual(len(self.config["tasks"]), 6)
        self.assertEqual(
            self.config["model"]["path"],
            "models/Llama-3.1-8B-Instruct",
        )
        self.assertEqual(
            self.config["tokenizer"]["path"],
            "models/Llama-3.1-8B-Instruct",
        )

    def test_session_file_inspection_rejects_missing_and_empty_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.jsonl"
            self.assertFalse(inspect_session_file(missing)["valid"])

            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            self.assertFalse(inspect_session_file(empty)["valid"])

    def test_session_file_inspection_accepts_basic_session_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            path.write_text(
                json.dumps({
                    "session": {
                        "id": "session",
                        "num_turns": 1,
                        "turn_1": {
                            "input_text": "prompt",
                            "response_ids": [1, 2, 3],
                        },
                    }
                })
                + "\n",
                encoding="utf-8",
            )
            self.assertTrue(inspect_session_file(path)["valid"])

    def test_no_result_directory_is_created_by_config_loading(self):
        result_root = REPO_ROOT / "evaluation" / "results"
        before = set(result_root.rglob("*")) if result_root.exists() else set()
        load_config()
        after = set(result_root.rglob("*")) if result_root.exists() else set()
        self.assertEqual(before, after)

    def test_model_weight_check_handles_a_directory_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            available, reason = model_files_are_available(Path(tmp))
            self.assertFalse(available)
            self.assertIn("weight", reason.lower())

    def test_baseline_validation_does_not_require_model_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model"
            tokenizer_path = root / "tokenizer"
            model_path.mkdir()
            tokenizer_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (tokenizer_path / "tokenizer_config.json").write_text(
                "{}", encoding="utf-8"
            )

            config = load_config()
            config["model"]["path"] = "model"
            config["tokenizer"]["path"] = "tokenizer"
            config["simulator"]["model"] = "model"

            errors = validate_config(
                config,
                repo_root=root,
                require_session_data=False,
            )
            self.assertFalse(any("Model weights unavailable" in e for e in errors))

    def test_manifest_path_is_adjacent_to_session_file(self):
        path = Path("/tmp/example_session_data.jsonl")
        self.assertEqual(
            manifest_path(path),
            Path("/tmp/example_session_data.jsonl.manifest.json"),
        )

    def test_normalized_metrics(self):
        summary = {
            "simulation_time": 12.5,
            "global_time": 300.0,
            "hit_rate_summary": {
                "global_hit_rate": 0.42,
                "average_hit_rate": 0.38,
                "global_hit_tokens_num": 420,
                "global_tokens": 1000,
                "total_requests": 25,
            },
        }
        metrics = normalized_metrics(summary)
        self.assertEqual(metrics["global_hit_rate"], 0.42)
        self.assertEqual(metrics["global_tokens"], 1000)

    def test_run_id_rejects_path_traversal(self):
        self.assertTrue(validate_run_id("unicache-2026-01-01"))
        self.assertFalse(validate_run_id("../outside"))
        self.assertFalse(validate_run_id("run/name"))

    def test_sharegpt_pipeline_has_dependency_stages(self):
        sharegpt = next(
            task for task in self.config["tasks"]
            if task["name"] == "ShareGPT"
        )
        stages = sharegpt["preparation"]
        self.assertEqual(
            [stage["name"] for stage in stages],
            [
                "clean-sharegpt",
                "deduplicate-sharegpt",
                "tokenize-session-data",
            ],
        )

    def test_dry_run_preparation_reports_pending_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {
                "tokenizer": {"path": "tokenizer"},
                "tasks": [{
                    "name": "Example",
                    "data_path": "generated/session.jsonl",
                    "preparation": [
                        {
                            "name": "prepare-intermediate",
                            "outputs": ["generated/intermediate.json"],
                            "inputs": [],
                            "command": ["python", "prepare.py"],
                        },
                        {
                            "name": "prepare-session",
                            "outputs": ["generated/session.jsonl"],
                            "inputs": ["generated/intermediate.json"],
                            "command": ["python", "tokenize.py"],
                        },
                    ],
                }],
            }
            actions = prepare_missing(config, Path(tmp), dry_run=True)

        self.assertEqual(
            [(action["action"], action.get("stage")) for action in actions],
            [
                ("prepare", "prepare-intermediate"),
                ("missing", None),
            ],
        )


if __name__ == "__main__":
    unittest.main()
