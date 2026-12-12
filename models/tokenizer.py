
"""
Character-level tokenizer for the decoder-only Transformer.

Features:
- Vocabulary construction
- Character-to-integer encoding
- Integer-to-character decoding
- Unknown character handling
- Vocabulary persistence using JSON
"""

import json
from pathlib import Path
from typing import Iterable


class CharacterTokenizer:
    """Converts individual characters into integer token IDs."""

    def __init__(self, unk_token: str = "[UNK]") -> None:
        if not unk_token:
            raise ValueError("Unknown token cannot be empty.")

        self.unk_token = unk_token
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the vocabulary."""
        return len(self.itos)

    @property
    def is_fitted(self) -> bool:
        return len(self.itos) > 0

    def fit(self, text: str) -> "CharacterTokenizer":
        """Build a vocabulary from the supplied training text."""

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if not text:
            raise ValueError("Cannot build a vocabulary from empty text.")

        characters = sorted(set(text))

        if self.unk_token in characters:
            raise ValueError(
                "Unknown token conflicts with a character in the corpus."
            )

        # Reserve ID 0 for unknown characters.
        self.itos = [self.unk_token] + characters

        self.stoi = {
            token: index
            for index, token in enumerate(self.itos)
        }

        return self

    def encode(self, text: str) -> list[int]:
        """Convert characters into integer token IDs."""

        if not self.is_fitted:
            raise RuntimeError("Fit the tokenizer before encoding text.")

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        return [
            self.stoi.get(character, 0)
            for character in text
        ]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert token IDs back into readable text."""

        if not self.is_fitted:
            raise RuntimeError("Fit the tokenizer before decoding tokens.")

        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()

        characters = []

        for token_id in token_ids:
            if not isinstance(token_id, int):
                raise TypeError("Token IDs must be integers.")

            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id}")

            if token_id == 0:
                characters.append("\uFFFD")
            else:
                characters.append(self.itos[token_id])

        return "".join(characters)

    def save(self, path: str | Path) -> None:
        """Save vocabulary to a JSON file."""

        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted tokenizer.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "unk_token": self.unk_token,
            "characters": self.itos[1:],
            "vocab_size": self.vocab_size,
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        """Load a saved tokenizer vocabulary."""

        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        characters = data["characters"]
        unk_token = data["unk_token"]

        if not isinstance(characters, list):
            raise ValueError("Invalid tokenizer vocabulary.")

        if not all(
            isinstance(character, str) and len(character) == 1
            for character in characters
        ):
            raise ValueError("Vocabulary must contain individual characters.")

        if len(set(characters)) != len(characters):
            raise ValueError("Vocabulary contains duplicate characters.")

        if unk_token in characters:
            raise ValueError("Unknown token conflicts with vocabulary.")

        tokenizer = cls(unk_token=unk_token)

        tokenizer.itos = [unk_token] + characters

        tokenizer.stoi = {
            token: index
            for index, token in enumerate(tokenizer.itos)
        }

        if data.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Saved vocabulary size does not match its contents.")

        return tokenizer
