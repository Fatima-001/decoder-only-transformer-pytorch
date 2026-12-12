
"""Unit tests for custom Transformer attention mechanisms."""

import unittest

import torch

from models.attention import (
    ScaledDotProductAttention,
    MultiHeadCausalSelfAttention,
)


class TestScaledDotProductAttention(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.attention = ScaledDotProductAttention(dropout=0.0)

    def test_output_shapes(self):
        query = torch.randn(2, 3, 5, 8)
        key = torch.randn(2, 3, 5, 8)
        value = torch.randn(2, 3, 5, 6)

        output, weights = self.attention(query, key, value)

        self.assertEqual(output.shape, (2, 3, 5, 6))
        self.assertEqual(weights.shape, (2, 3, 5, 5))

    def test_attention_probabilities_sum_to_one(self):
        query = torch.randn(2, 4, 6, 8)
        key = torch.randn(2, 4, 6, 8)
        value = torch.randn(2, 4, 6, 8)

        _, weights = self.attention(query, key, value)

        sums = weights.sum(dim=-1)

        self.assertTrue(
            torch.allclose(sums, torch.ones_like(sums), atol=1e-6)
        )

    def test_masked_positions_receive_zero_attention(self):
        query = torch.randn(1, 2, 4, 8)
        key = torch.randn(1, 2, 4, 8)
        value = torch.randn(1, 2, 4, 8)

        mask = torch.triu(
            torch.ones(4, 4, dtype=torch.bool),
            diagonal=1,
        )

        _, weights = self.attention(
            query,
            key,
            value,
            attn_mask=mask,
        )

        expanded_mask = mask.view(1, 1, 4, 4).expand_as(weights)

        masked_weights = weights.masked_select(expanded_mask)

        self.assertTrue(
            torch.equal(masked_weights, torch.zeros_like(masked_weights))
        )

    def test_invalid_mask_type_raises_error(self):
        query = torch.randn(1, 2, 4, 8)
        key = torch.randn(1, 2, 4, 8)
        value = torch.randn(1, 2, 4, 8)

        invalid_mask = torch.zeros(4, 4)

        with self.assertRaises(TypeError):
            self.attention(
                query,
                key,
                value,
                attn_mask=invalid_mask,
            )


class TestMultiHeadCausalSelfAttention(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = MultiHeadCausalSelfAttention(
            d_model=16,
            num_heads=4,
            dropout=0.0,
        )

    def test_output_shape(self):
        x = torch.randn(2, 8, 16)

        output = self.model(x)

        self.assertEqual(output.shape, (2, 8, 16))

    def test_attention_weights_shape(self):
        x = torch.randn(2, 6, 16)

        output, weights = self.model(
            x,
            return_attention=True,
        )

        self.assertEqual(output.shape, (2, 6, 16))
        self.assertEqual(weights.shape, (2, 4, 6, 6))

    def test_causal_masking(self):
        x = torch.randn(2, 6, 16)

        _, weights = self.model(
            x,
            return_attention=True,
        )

        mask = torch.triu(
            torch.ones(6, 6, dtype=torch.bool),
            diagonal=1,
        )

        expanded_mask = mask.view(1, 1, 6, 6).expand_as(weights)

        masked_weights = weights.masked_select(expanded_mask)

        self.assertTrue(
            torch.equal(masked_weights, torch.zeros_like(masked_weights))
        )

    def test_future_tokens_do_not_affect_previous_outputs(self):
        self.model.eval()

        x1 = torch.randn(1, 6, 16)

        x2 = x1.clone()

        # Change tokens after the first position.
        x2[:, 1:, :] += 10.0

        with torch.no_grad():
            output1 = self.model(x1)
            output2 = self.model(x2)

        # The first position cannot attend to future positions.
        self.assertTrue(
            torch.allclose(output1[:, 0, :], output2[:, 0, :], atol=1e-6)
        )

    def test_gradient_backpropagation(self):
        x = torch.randn(2, 5, 16, requires_grad=True)

        output = self.model(x)

        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(x.grad)

        self.assertTrue(torch.isfinite(x.grad).all())

    def test_invalid_head_configuration(self):
        with self.assertRaises(ValueError):
            MultiHeadCausalSelfAttention(
                d_model=16,
                num_heads=3,
            )

    def test_invalid_input_dimension(self):
        invalid_input = torch.randn(2, 5, 12)

        with self.assertRaises(ValueError):
            self.model(invalid_input)


if __name__ == "__main__":
    unittest.main()
