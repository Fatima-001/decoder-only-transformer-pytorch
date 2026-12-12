
"""Tests for the MiniGPT architecture experiment runner."""

import unittest

import torch

from training.run_experiments import (
    make_training_batches,
    validate_experiments,
    EXPERIMENTS,
)


class TestExperimentRunner(unittest.TestCase):

    def setUp(self):
        self.data = torch.arange(1000, dtype=torch.long)

    def test_training_batch_shapes(self):
        x, y = make_training_batches(
            self.data,
            batch_size=4,
            block_size=8,
            steps=5,
            seed=42,
        )

        self.assertEqual(x.shape, (5, 4, 8))
        self.assertEqual(y.shape, (5, 4, 8))

    def test_next_token_alignment(self):
        x, y = make_training_batches(
            self.data,
            batch_size=4,
            block_size=8,
            steps=5,
            seed=42,
        )

        self.assertTrue(
            torch.equal(x[:, :, 1:], y[:, :, :-1])
        )

    def test_training_batches_are_reproducible(self):
        x1, y1 = make_training_batches(
            self.data, 4, 8, 5, seed=42
        )

        x2, y2 = make_training_batches(
            self.data, 4, 8, 5, seed=42
        )

        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))

    def test_all_experiment_configurations_are_valid(self):
        validate_experiments()

        self.assertEqual(len(EXPERIMENTS), 7)

        names = [
            experiment["name"]
            for experiment in EXPERIMENTS
        ]

        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
