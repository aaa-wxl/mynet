import json
import tempfile
import unittest
from pathlib import Path

from experiments.summarize_folds import summarize_runs


class SummarizeFoldsTests(unittest.TestCase):
    def test_summarize_runs_reads_fold_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for fold, accuracy in ((0, 0.5), (1, 0.7)):
                run_dir = root / f"hmstenet_original_f{fold}"
                run_dir.mkdir()
                with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                    handle.write(json.dumps({"test_accuracy": accuracy, "test_macro_f1": accuracy}) + "\n")

            summary = summarize_runs(root, "hmstenet_original_f", [0, 1, 2])
            self.assertEqual(summary["found"], 2)
            self.assertEqual(summary["missing"], ["hmstenet_original_f2"])
            self.assertAlmostEqual(summary["metrics"]["test_accuracy"]["mean"], 0.6)


if __name__ == "__main__":
    unittest.main()
