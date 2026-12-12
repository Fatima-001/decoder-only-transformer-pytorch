
"""Tests for the decoder-only Transformer architecture."""

import unittest

import torch

from models.transformer import (
    DecoderOnlyTransformer,
    FeedForward,
    TransformerBlock,
)


class TestDecoderOnlyTransformer(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = DecoderOnlyTransformer(
            vocab_size=32,
            d_model=16,
            num_heads=4,
            num_layers=2,
            block_size=12,
            dropout=0.0,
        )

    def test_forward_output_shape(self):
        tokens = torch.randint(0, 32, (2, 8))

        logits, loss = self.model(tokens)

        self.assertEqual(logits.shape, (2, 8, 32))
        self.assertIsNone(loss)

    def test_forward_with_targets(self):
        tokens = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        logits, loss = self.model(tokens, targets)

        self.assertEqual(logits.shape, (2, 8, 32))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))

    def test_gradient_backpropagation(self):
        tokens = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        _, loss = self.model(tokens, targets)

        loss.backward()

        self.assertIsNotNone(
            self.model.token_embedding.weight.grad
        )

        self.assertTrue(
            torch.isfinite(
                self.model.token_embedding.weight.grad
            ).all()
        )

    def test_future_tokens_do_not_affect_previous_logits(self):
        self.model.eval()

        tokens1 = torch.randint(0, 32, (1, 8))
        tokens2 = tokens1.clone()

        # Modify future tokens starting at position 3.
        tokens2[:, 3:] = (tokens2[:, 3:] + 1) % 32

        with torch.no_grad():
            logits1, _ = self.model(tokens1)
            logits2, _ = self.model(tokens2)

        # Earlier positions must remain unchanged.
        self.assertTrue(
            torch.allclose(
                logits1[:, :3, :],
                logits2[:, :3, :],
                atol=1e-6,
            )
        )

    def test_context_length_validation(self):
        invalid_tokens = torch.randint(0, 32, (1, 13))

        with self.assertRaises(ValueError):
            self.model(invalid_tokens)

    def test_input_dimension_validation(self):
        invalid_tokens = torch.randint(0, 32, (8,))

        with self.assertRaises(ValueError):
            self.model(invalid_tokens)

    def test_input_dtype_validation(self):
        invalid_tokens = torch.randn(2, 8)

        with self.assertRaises(TypeError):
            self.model(invalid_tokens)

    def test_weight_tying(self):
        self.assertIs(
            self.model.token_embedding.weight,
            self.model.lm_head.weight,
        )

    def test_parameter_count(self):
        count = self.model.count_parameters()

        self.assertGreater(count, 0)

        print(f"\nTest model parameters: {count:,}")

    def test_autoregressive_generation(self):
        self.model.eval()

        starting_tokens = torch.randint(0, 32, (1, 5))

        generated = self.model.generate(
            starting_tokens,
            max_new_tokens=10,
            temperature=1.0,
            top_k=5,
        )

        self.assertEqual(generated.shape, (1, 15))

        self.assertTrue(torch.all(generated >= 0))
        self.assertTrue(torch.all(generated < 32))

    def test_generation_restores_model_mode(self):
        self.model.train()

        starting_tokens = torch.randint(0, 32, (1, 5))

        self.model.generate(
            starting_tokens,
            max_new_tokens=2,
        )

        self.assertTrue(self.model.training)

    def test_zero_token_generation(self):
        starting_tokens = torch.randint(0, 32, (1, 5))

        generated = self.model.generate(
            starting_tokens,
            max_new_tokens=0,
        )

        self.assertTrue(torch.equal(generated, starting_tokens))


class TestTransformerComponents(unittest.TestCase):

    def test_feed_forward_shape(self):
        module = FeedForward(d_model=16, dropout=0.0)

        x = torch.randn(2, 8, 16)

        output = module(x)

        self.assertEqual(output.shape, (2, 8, 16))

    def test_transformer_block_shape(self):
        block = TransformerBlock(
            d_model=16,
            num_heads=4,
            dropout=0.0,
        )

        x = torch.randn(2, 8, 16)

        output = block(x)

        self.assertEqual(output.shape, (2, 8, 16))


if __name__ == "__main__":
    unittest.main()
