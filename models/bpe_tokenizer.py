
"""Reusable byte-level BPE tokenizer for MiniGPT."""

from pathlib import Path

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)


class ByteLevelBPETokenizer:
    """Train, encode, decode, save and load a byte-level BPE tokenizer."""

    def __init__(self, backend: Tokenizer):
        if not isinstance(backend, Tokenizer):
            raise TypeError("backend must be a Tokenizer instance.")

        self.backend = backend
        self.unk_token_id = backend.token_to_id("[UNK]")

        if self.unk_token_id is None:
            raise ValueError("Tokenizer must contain an [UNK] token.")

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @classmethod
    def train_from_file(
        cls,
        train_file: str | Path,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> "ByteLevelBPETokenizer":

        train_file = Path(train_file)

        if not train_file.is_file():
            raise FileNotFoundError(train_file)

        if vocab_size < 256:
            raise ValueError(
                "Vocabulary size must accommodate the byte alphabet."
            )

        if min_frequency < 1:
            raise ValueError("min_frequency must be positive.")

        backend = Tokenizer(
            models.BPE(unk_token="[UNK]")
        )

        backend.pre_tokenizer = (
            pre_tokenizers.ByteLevel(
                add_prefix_space=False
            )
        )

        backend.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=["[UNK]"],
            initial_alphabet=(
                pre_tokenizers.ByteLevel.alphabet()
            ),
            show_progress=True,
        )

        print("Training byte-level BPE tokenizer...")
        print("Training file:", train_file)
        print("Target vocabulary:", vocab_size)

        backend.train(
            [str(train_file)],
            trainer=trainer,
        )

        return cls(backend)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        return self.backend.encode(text).ids

    def decode(self, token_ids) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()

        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("Token IDs must be a list or tuple.")

        if any(
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            for token_id in token_ids
        ):
            raise TypeError("Token IDs must be integers.")

        return self.backend.decode(
            list(token_ids),
            skip_special_tokens=True,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        backend = Tokenizer.from_file(str(path))

        return cls(backend)
