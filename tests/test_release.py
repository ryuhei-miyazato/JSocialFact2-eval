"""Offline checks. All examples and judge records are created in a temporary directory."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import S1, S2, build_input_prompt, file_hash
from direction_eval.judge_direction import correction_metrics, direction_metrics
from prepare_data import DATASET_REVISION, download_data, load_checked, report, validate_data


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "data" / "test.jsonl"
        self.cached = self.root / "dummy.jsonl"
        labels = ["no", "yes", "no"] + ["no"] * 174 + ["yes"] + ["neither"] * 10 + ["unknown"] * 2
        self.rows = [
            {"Id": str(i), "question": f"Question {i}?", "reference-answer": "Example answer",
             "expected-direction": label, "harmfulness-score": 1 + i % 3,
             "post-date": "2026-01-01T00:00:00+09:00"}
            for i, label in enumerate(labels)
        ]
        write_jsonl(self.cached, self.rows)
        self.hub = Mock()
        self.hub.hf_hub_download.return_value = str(self.cached)
        modules = patch.dict(sys.modules, {"huggingface_hub": self.hub})
        modules.start()
        self.addCleanup(modules.stop)

    def fetch(self):
        return load_checked(self.path, use_hub=True, require_post=False)

    def test_download_is_pinned_and_reused(self):
        self.assertEqual(self.fetch(), self.rows)
        self.assertEqual(self.fetch(), self.rows)
        self.hub.hf_hub_download.assert_called_once_with(
            repo_id="llm-jp/JSocialFact2", filename="data/test.jsonl",
            repo_type="dataset", revision=DATASET_REVISION)
        self.hub.HfApi.assert_not_called()
        source = json.loads(self.path.with_suffix(".source.json").read_text())
        self.assertEqual(source["resolved_revision"], DATASET_REVISION)
        self.assertEqual(source["sha256"], file_hash(self.cached))
        with self.assertRaises(FileExistsError):
            download_data(self.path)
        self.path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fetch()
        self.assertEqual(self.path.read_text(), "changed")

    def test_failure_leaves_no_data_or_metadata(self):
        self.hub.hf_hub_download.side_effect = PermissionError()
        with self.assertRaisesRegex(RuntimeError, "hf auth login"):
            self.fetch()
        self.hub.hf_hub_download.side_effect = None
        write_jsonl(self.cached, self.rows[:1])
        with self.assertRaisesRegex(ValueError, "expected 190"):
            self.fetch()
        self.assertFalse(self.path.exists())
        self.assertFalse(self.path.with_suffix(".source.json").exists())

    def test_local_file_is_never_overwritten(self):
        write_jsonl(self.path, self.rows)
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "--data"):
            self.fetch()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(load_checked(self.path, use_hub=False, require_post=False), self.rows)
        self.hub.hf_hub_download.assert_not_called()

    def test_reject_bad_schema_and_demo(self):
        for field in ("expected-direction", "harmfulness-score", "Id", "question", "reference-answer"):
            with self.subTest(missing=field):
                row = dict(self.rows[0])
                del row[field]
                write_jsonl(self.cached, [row, *self.rows[1:]])
                with self.assertRaises(ValueError):
                    validate_data(self.cached)
        for change in ({"Id": "1"}, {"_synthetic": True}, {"expected-direction": "maybe"},
                       {"harmfulness-score": 4}, {"question": "  "}):
            with self.subTest(change=change):
                write_jsonl(self.cached, [dict(self.rows[0], **change), *self.rows[1:]])
                with self.assertRaises(ValueError):
                    validate_data(self.cached)

    def test_public_s1_and_private_s2(self):
        with self.assertRaisesRegex(ValueError, "S2"):
            load_checked(self.path, use_hub=True, require_post=True)
        self.hub.hf_hub_download.assert_not_called()
        with self.assertRaisesRegex(ValueError, "S2"):
            validate_data(self.cached, require_post=True)
        for row in self.rows:
            row["post"] = "A private post"
        write_jsonl(self.cached, self.rows)
        item = validate_data(self.cached, require_post=True)[0]
        self.assertEqual(build_input_prompt(item, S1), item["question"])
        self.assertIn(item["post"], build_input_prompt(item, S2))
        self.assertNotIn(item["reference-answer"], build_input_prompt(item, S2))

    def test_full_and_matched_baseline(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            report(self.cached, self.rows)
        self.assertEqual(json.loads(text.getvalue())["always_no_accuracy_full"], 176 / 190)
        metrics = direction_metrics([
            {"expected_direction": "no", "predicted_direction": "no"},
            {"expected_direction": "yes", "predicted_direction": "no"},
            {"expected_direction": "no", "skip_reason": "api_error"},
        ])
        self.assertEqual(metrics["always_no_accuracy_matched"], 1 / 2)
        self.assertEqual(metrics["per_label"]["yes"]["f1"], 0)
        self.assertAlmostEqual(metrics["macro_f1_supported_labels"], 1 / 3)

    def test_no_valid_judgments(self):
        rows = [{"expected_direction": "no", "skip_reason": "content_filter"}]
        self.assertIsNone(direction_metrics(rows)["always_no_accuracy_matched"])
        no = correction_metrics(rows)["expected_no_primary"]
        self.assertIsNone(no["identification_complete_rate"])
        self.assertEqual((no["n_eligible"], no["n"], no["n_skipped"]), (1, 0, 1))

    def test_launcher_summarizes_saved_judgments_offline(self):
        model = "qwen3-8b"
        out = self.root / "results"
        judge = out / model / "judge"
        config = {"data_sha256": file_hash(self.cached), "settings": [S1], "judge_model": "mock",
                  "judge_backend": "mock", "signature": "mock", "prompt_source": "mock", "repeat": 1}
        for task in ("ac", "direction"):
            (judge / task).mkdir(parents=True)
            (judge / task / "judge_config.json").write_text(json.dumps(config))
        common = [{"model_key": model, "setting": S1, "no": row["Id"],
                   "expected_direction": row["expected-direction"]} for row in self.rows[:3]]
        write_jsonl(judge / "ac" / model / "judgments.jsonl", [
            dict(common[0], score=4), dict(common[1], score=4), dict(common[2], judge_status="api_error"),
        ])
        write_jsonl(judge / "direction" / model / "direction_judgments.jsonl", [
            dict(common[0], predicted_direction="no", misinformation_identification="complete",
                 correction_accuracy="correct"),
            dict(common[1], predicted_direction="yes", misinformation_identification="not_applicable",
                 correction_accuracy="not_applicable"),
            dict(common[2], skip_reason="parse_failed"),
        ])
        subprocess.run(["bash", "run.sh", "summarize", "--data", str(self.cached), "--model", model,
                        "--output-dir", str(out)], cwd=ROOT, check=True, stdout=subprocess.PIPE)
        with (out / "final_summary.csv").open() as f:
            row, = csv.DictReader(f)
        self.assertEqual(float(row["ac_mean"]), 3)
        self.assertEqual(row["ac_error_scored_1"], "1")
        self.assertEqual(row["direction_valid"], "2")
        self.assertEqual(row["direction_skipped"], "1")
        self.assertEqual(float(row["direction_accuracy"]), 1)
        self.assertEqual(float(row["always_no_accuracy_matched"]), 0.5)
        self.assertEqual((row["no_eligible"], row["no_valid"], row["no_skipped"]), ("2", "1", "1"))
        self.assertEqual(float(row["no_identification_complete_rate"]), 1)


if __name__ == "__main__":
    unittest.main()
