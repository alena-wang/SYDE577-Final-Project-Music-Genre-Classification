"""Regression tests for the parameter-matched study's aggregation and audit gate."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("librosa")
                     and importlib.util.find_spec("matplotlib"), "install requirements.txt")
class MatchedStudyTests(unittest.TestCase):
    def test_five_seed_sample_sd_and_duplicate_rejection(self):
        from genre.matched_study import summarize

        rows = [{"seed": 577 + i, "score": i} for i in range(5)]
        result = summarize(rows, ("score",))
        self.assertEqual(result["runs"], 5)
        self.assertEqual(result["mean_score"], 2)
        self.assertAlmostEqual(result["sd_score"], 2.5**0.5)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            summarize(rows[:4] + [rows[0]], ("score",))

    def test_changed_fingerprint_prevents_test_scoring(self):
        from genre.matched_study import run_study

        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "evaluation"
            output.mkdir()
            (output / "audit.json").write_text(json.dumps({"runs": {"previous": "hash"}}))
            (output / "audited-train-validation.csv").write_text("configuration,seed\n")
            with patch("genre.matched_study.verify_inputs", return_value=({}, {"runs": {}})), \
                    patch("genre.matched_study.np.load"), \
                    patch("genre.matched_study.write_results") as score:
                with self.assertRaisesRegex(ValueError, "changed after audit"):
                    run_study("test", root / "dataset.npz", root / "baseline", root / "matched", output)
            score.assert_not_called()
            self.assertFalse((output / "test-attempt.json").exists())
