
"""Tests for extracting attention weights from the full model."""

import unittest

import torch

from models.transformer import DecoderOnlyTransformer


class TestAttentionExtraction(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = DecoderOnlyTransformer(
            vocab_size=77,
            d_model=64,
            num_heads=4,
            num_layers=2,
            block_size=96,
            dropout=0.0,
        )

        self.model.eval()

        self.tokens = torch.randint(
            0, 77, (1, 12)
        )

    def test_default_forward_interface_unchanged(self):
        result = self.model(self.tokens)

        self.assertEqual(len(result), 2)

        logits, loss = result

        self.assertEqual(logits.shape, (1, 12, 77))
        self.assertIsNone(loss)

    def test_attention_extraction_returns_three_values(self):
        result = self.model(
            self.tokens,
            return_attentions=True,
        )

        self.assertEqual(len(result), 3)

        logits, loss, attentions = result

        self.assertEqual(logits.shape, (1, 12, 77))
        self.assertIsNone(loss)
        self.assertEqual(len(attentions), 2)

    def test_attention_matrix_shapes(self):
        _, _, attentions = self.model(
            self.tokens,
            return_attentions=True,
        )

        for attention in attentions:

            self.assertEqual(
                attention.shape,
                (1, 4, 12, 12),
            )

    def test_causal_future_positions_are_zero(self):
        _, _, attentions = self.model(
            self.tokens,
            return_attentions=True,
        )

        for attention in attentions:

            for query_position in range(12):

                future_attention = attention[
                    0,
                    :,
                    query_position,
                    query_position + 1:
                ]

                self.assertTrue(
                    torch.equal(
                        future_attention,
                        torch.zeros_like(future_attention),
                    )
                )

    def test_attention_probabilities_are_normalized(self):
        _, _, attentions = self.model(
            self.tokens,
            return_attentions=True,
        )

        for attention in attentions:

            sums = attention.sum(dim=-1)

            self.assertTrue(
                torch.allclose(
                    sums,
                    torch.ones_like(sums),
                    atol=1e-6,
                )
            )


if __name__ == "__main__":
    unittest.main()
