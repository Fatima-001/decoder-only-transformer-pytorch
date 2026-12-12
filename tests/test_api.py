
"""API tests for MiniGPT Studio."""

import json
import tempfile
import unittest

from pathlib import Path

from models.tokenizer import CharacterTokenizer
from models.transformer import DecoderOnlyTransformer

from backend.app import create_app


class TestMiniGPTAPI(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.metrics_path = (
            Path(self.temp_dir.name) / "metrics.json"
        )

        self.metrics_path.write_text(
            json.dumps({
                "experiment": "test",
                "parameter_count": 1000,
                "records": [
                    {
                        "step": 10,
                        "train_loss": 2.5,
                        "validation_loss": 2.6,
                        "validation_perplexity": 13.46,
                    }
                ],
            }),
            encoding="utf-8",
        )

        self.tokenizer = CharacterTokenizer().fit(
            "Hamlet\nTo be, or not to be.\n"
        )

        self.model = DecoderOnlyTransformer(
            vocab_size=self.tokenizer.vocab_size,
            d_model=8,
            num_heads=2,
            num_layers=1,
            block_size=16,
            dropout=0.0,
        )

        metadata = {
            "model_config": {
                "vocab_size": self.tokenizer.vocab_size,
                "d_model": 8,
                "num_heads": 2,
                "num_layers": 1,
                "block_size": 16,
                "dropout": 0.0,
            },
            "training_config": {
                "max_steps": 10,
            },
            "step": 10,
            "validation_loss": 2.6,
            "parameter_count": self.model.count_parameters(),
        }

        self.app = create_app(
            model=self.model,
            tokenizer=self.tokenizer,
            checkpoint_metadata=metadata,
            metrics_path=self.metrics_path,
        )

        self.app.config["TESTING"] = True

        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_health_endpoint(self):

        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])

    def test_model_info_endpoint(self):

        response = self.client.get("/api/model-info")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["model_name"], "MiniGPT")
        self.assertEqual(data["embedding_dimension"], 8)
        self.assertEqual(data["attention_heads"], 2)
        self.assertEqual(data["transformer_layers"], 1)
        self.assertEqual(
            data["vocabulary_size"],
            self.tokenizer.vocab_size,
        )

    def test_metrics_endpoint(self):

        response = self.client.get("/api/metrics")

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["experiment"], "test")
        self.assertEqual(len(data["records"]), 1)

    def test_generation_endpoint(self):

        response = self.client.post(
            "/api/generate",
            json={
                "prompt": "To be",
                "max_new_tokens": 5,
                "temperature": 0.8,
                "top_k": 3,
                "seed": 42,
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["model"], "MiniGPT")
        self.assertEqual(data["prompt"], "To be")
        self.assertEqual(data["generated_tokens"], 5)
        self.assertEqual(len(data["continuation"]), 5)

        self.assertIn("generated_text", data)

    def test_generation_rejects_empty_prompt(self):

        response = self.client.post(
            "/api/generate",
            json={"prompt": ""},
        )

        self.assertEqual(response.status_code, 400)

    def test_generation_rejects_invalid_temperature(self):

        response = self.client.post(
            "/api/generate",
            json={
                "prompt": "Hamlet",
                "temperature": 5.0,
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_generation_rejects_invalid_token_limit(self):

        response = self.client.post(
            "/api/generate",
            json={
                "prompt": "Hamlet",
                "max_new_tokens": 1000,
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_generation_rejects_invalid_json_body(self):

        response = self.client.post(
            "/api/generate",
            data="not json",
            content_type="text/plain",
        )

        self.assertEqual(response.status_code, 400)

    def test_attention_endpoint(self):

        response = self.client.post(
            "/api/attention",
            json={"prompt": "To be"},
        )

        self.assertEqual(response.status_code, 200)

        data = response.get_json()

        self.assertEqual(data["number_of_layers"], 1)
        self.assertEqual(data["number_of_heads"], 2)
        self.assertEqual(data["sequence_length"], 5)

        self.assertEqual(len(data["layers"]), 1)

        heads = data["layers"][0]["heads"]

        self.assertEqual(len(heads), 2)

        self.assertEqual(len(heads[0]), 5)
        self.assertEqual(len(heads[0][0]), 5)

    def test_attention_rejects_long_prompt(self):

        response = self.client.post(
            "/api/attention",
            json={"prompt": "H" * 17},
        )

        self.assertEqual(response.status_code, 400)

    def test_missing_prompt_rejected_by_attention(self):

        response = self.client.post(
            "/api/attention",
            json={"prompt": ""},
        )

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
