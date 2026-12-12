
"""Unit tests for the custom character tokenizer."""

import tempfile
import unittest
from pathlib import Path

from models.tokenizer import CharacterTokenizer


class TestCharacterTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.text = "HAMLET\nPrince Hamlet"

        self.tokenizer.fit(self.text)

    def test_vocabulary_creation(self):
        self.assertGreater(self.tokenizer.vocab_size, 1)

        self.assertEqual(
            self.tokenizer.vocab_size,
            len(self.tokenizer.stoi),
        )

    def test_encoding(self):
        encoded = self.tokenizer.encode("HAMLET")

        self.assertEqual(len(encoded), 6)
        self.assertTrue(all(isinstance(i, int) for i in encoded))

    def test_decoding(self):
        encoded = self.tokenizer.encode(self.text)

        decoded = self.tokenizer.decode(encoded)

        self.assertEqual(decoded, self.text)

    def test_unknown_character_handling(self):
        encoded = self.tokenizer.encode("HAMLETΩ")

        self.assertEqual(encoded[-1], 0)

        decoded = self.tokenizer.decode(encoded)

        self.assertEqual(decoded[-1], "\uFFFD")

    def test_vocabulary_consistency(self):
        for character, token_id in self.tokenizer.stoi.items():
            if character != self.tokenizer.unk_token:
                self.assertEqual(
                    self.tokenizer.itos[token_id],
                    character,
                )

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            CharacterTokenizer().fit("")

    def test_unfitted_tokenizer_rejected(self):
        tokenizer = CharacterTokenizer()

        with self.assertRaises(RuntimeError):
            tokenizer.encode("HAMLET")

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "tokenizer.json"

            self.tokenizer.save(path)

            loaded = CharacterTokenizer.load(path)

            self.assertEqual(
                loaded.vocab_size,
                self.tokenizer.vocab_size,
            )

            self.assertEqual(
                loaded.encode(self.text),
                self.tokenizer.encode(self.text),
            )

    def test_invalid_token_id(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([9999])


if __name__ == "__main__":
    unittest.main()
