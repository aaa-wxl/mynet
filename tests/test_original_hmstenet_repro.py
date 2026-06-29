import unittest
from pathlib import Path

import torch

from model.network import MutilModal
from model.seed_vig_hmstenet_dataset import (
    SeedVIGHMSTENetDataset,
    perclos_to_class,
)


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "SEED-VIG"


class OriginalHMSTENetReproTests(unittest.TestCase):
    def test_perclos_thresholds_match_current_experiments(self):
        labels = perclos_to_class(torch.tensor([0.10, 0.35, 0.36, 0.70, 0.71]))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 2])

    def test_seed_vig_dataset_returns_original_hmstenet_shapes(self):
        dataset = SeedVIGHMSTENetDataset(
            DATA_ROOT,
            split="train",
            fold=0,
            sequence_length=8,
        )
        sample = dataset[0]
        self.assertEqual(tuple(sample["eeg"].shape), (3, 17, 16))
        self.assertEqual(tuple(sample["eog"].shape), (36,))
        self.assertEqual(sample["label"].ndim, 0)
        self.assertEqual(sample["perclos"].ndim, 0)

    def test_original_hmstenet_forward_returns_three_class_logits(self):
        model = MutilModal(num_classes=3)
        eeg = torch.randn(2, 3, 17, 16)
        eog = torch.randn(2, 36)
        logits = model(eeg, eog)
        self.assertEqual(tuple(logits.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
