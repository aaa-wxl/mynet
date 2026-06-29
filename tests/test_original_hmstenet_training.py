import tempfile
import unittest
from pathlib import Path

from experiments.train_original_hmstenet import run_training


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "SEED-VIG"


class OriginalHMSTENetTrainingTests(unittest.TestCase):
    def test_one_batch_training_writes_metrics_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = run_training(
                data_root=DATA_ROOT,
                epochs=1,
                batch_size=2,
                max_batches=1,
                eval_max_batches=1,
                fold=0,
                run_dir=tmpdir,
                device="cpu",
            )
            self.assertIn("test_accuracy", metrics)
            self.assertIn("test_macro_f1", metrics)
            self.assertTrue((Path(tmpdir) / "metrics.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "best_model.pt").exists())


if __name__ == "__main__":
    unittest.main()
