"""First-sprint regression tests (runs cleanly with or without pandas installed)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import Req
from evaluation import summarize_unlabeled_predictions
from features import extract
from generate_train_extra import DATA_DIR, generate
from ifg.data.external import prepare_unlabeled_external_rows
from text_processing import preprocess_text

try:
    import pandas as pd
    from evaluation import prepare_unlabeled_external_data
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


class TextPreprocessingTests(unittest.TestCase):
    def test_trims_outer_whitespace_without_rewriting_message_content(self):
        self.assertEqual(preprocess_text(" \tHi  there!\n"), "Hi  there!")
        np.testing.assert_array_equal(extract("  Hi  there! "), extract("Hi  there!"))

    def test_rejects_empty_or_non_string_text(self):
        with self.assertRaises(ValueError):
            preprocess_text(" \t\n")
        with self.assertRaises(TypeError):
            preprocess_text(None)  # type: ignore[arg-type]

    def test_api_model_normalizes_and_rejects_whitespace_only_input(self):
        self.assertEqual(Req(text="  hello  ").text, "hello")
        with self.assertRaises(ValidationError):
            Req(text="   ")


class GeneratedDataTests(unittest.TestCase):
    def test_default_destination_is_data_directory_and_outputs_are_usable(self):
        self.assertEqual(DATA_DIR, PROJECT_ROOT / "data")
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "data"
            with patch("generate_train_extra.DATA_DIR", output_dir):
                train_path, heldout_path = generate()

            self.assertEqual(train_path, output_dir / "train_extra.csv")
            self.assertEqual(heldout_path, output_dir / "heldout_families.csv")
            with open(train_path, encoding="utf-8", newline="") as f1, open(heldout_path, encoding="utf-8", newline="") as f2:
                train = list(csv.DictReader(f1))
                heldout = list(csv.DictReader(f2))
            self.assertGreater(len(train), 0)
            self.assertGreater(len(heldout), 0)
            self.assertEqual(set(train[0].keys()), set(heldout[0].keys()))
            self.assertFalse({r["FAMILY"] for r in train} & {r["FAMILY"] for r in heldout})


class ExternalEvaluationTests(unittest.TestCase):
    def test_external_rows_remain_unlabeled_and_empty_or_duplicate_text_is_removed(self):
        rows = [
            {"MainText": " Hello! ", "Malicious": 0},
            {"MainText": None, "Malicious": None},
            {"MainText": "   ", "Malicious": 1},
            {"MainText": "hello", "Malicious": 0},
            {"MainText": "Different message", "Malicious": 1},
        ]
        prepared = prepare_unlabeled_external_rows(rows)
        self.assertEqual([r["text"] for r in prepared], ["Hello!", "Different message"])
        self.assertNotIn("IS_SMISHING", prepared[0])
        self.assertEqual([r["Malicious"] for r in prepared], [0, 1])

    @unittest.skipUnless(HAS_PANDAS, "pandas optional dependency not installed")
    def test_external_dataframe_wrapper(self):
        data = pd.DataFrame({
            "MainText": [" Hello! ", None, "   ", "hello", "Different message"],
            "Malicious": [0, None, 1, 0, 1],
        })
        prepared = prepare_unlabeled_external_data(data)
        self.assertEqual(prepared["text"].tolist(), ["Hello!", "Different message"])

    def test_unlabeled_summary_reports_prediction_rate_not_recall(self):
        summary = summarize_unlabeled_predictions([0.2, 0.5, 0.9])
        self.assertEqual(
            summary,
            {"n": 3, "threshold": 0.5, "predicted_positive": 2, "predicted_positive_rate": 0.6667},
        )
        self.assertNotIn("recall", summary)

    def test_unlabeled_summary_rejects_invalid_scores(self):
        with self.assertRaises(ValueError):
            summarize_unlabeled_predictions([])
        with self.assertRaises(ValueError):
            summarize_unlabeled_predictions([float("nan")])


if __name__ == "__main__":
    unittest.main()
