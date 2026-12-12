
"""Tests for MiniGPT training utilities."""

import unittest
import torch

from training.train import get_batch, estimate_loss
from models.transformer import DecoderOnlyTransformer


class TestTrainingUtilities(unittest.TestCase):

    def test_batch_shapes(self):
        data = torch.arange(100)

        x, y = get_batch(data, batch_size=4, block_size=8)

        self.assertEqual(x.shape, (4, 8))
        self.assertEqual(y.shape, (4, 8))

    def test_next_character_target_alignment(self):
        data = torch.arange(100)

        x, y = get_batch(data, batch_size=4, block_size=8)

        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_short_dataset_rejected(self):
        data = torch.arange(8)

        with self.assertRaises(ValueError):
            get_batch(data, batch_size=2, block_size=8)

    def test_non_one_dimensional_dataset_rejected(self):
        data = torch.zeros(4, 8, dtype=torch.long)

        with self.assertRaises(ValueError):
            get_batch(data, batch_size=2, block_size=4)

    def test_loss_estimation(self):
        torch.manual_seed(42)

        model = DecoderOnlyTransformer(
            vocab_size=12,
            d_model=16,
            num_heads=4,
            num_layers=1,
            block_size=8,
            dropout=0.0,
        )

        train_data = torch.randint(0, 12, (100,))
        validation_data = torch.randint(0, 12, (50,))

        results = estimate_loss(
            model,
            train_data,
            validation_data,
            batch_size=2,
            block_size=8,
            eval_iters=2,
        )

        self.assertTrue(torch.isfinite(torch.tensor(results["train"])))
        self.assertTrue(torch.isfinite(torch.tensor(results["validation"])))
        self.assertGreater(results["validation_perplexity"], 0)


if __name__ == "__main__":
    unittest.main()
