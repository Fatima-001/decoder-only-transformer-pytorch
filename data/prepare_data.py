
"""
Reproducible Hamlet dataset preparation pipeline.

Source: Folger Shakespeare Library
Task: Character-level autoregressive language modeling.
"""

import hashlib
import json
import re
from pathlib import Path

import torch

from models.tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data" / "hamlet.txt"
OUTPUT_DIR = ROOT / "data" / "processed"

TRAIN_RATIO = 0.90

SOURCE_URL = (
    "https://www.folger.edu/explore/shakespeares-works/"
    "Hamlet/read/"
)

LICENSE = "CC BY-NC 3.0"


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of the original dataset."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def extract_play_text(raw_text: str) -> str:
    """Extract the play beginning at ACT 1."""

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Dataset is empty or invalid.")

    text = raw_text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    match = re.search(r"(?m)^ACT 1[ \t]*$", text)

    if match is None:
        raise ValueError("Could not locate ACT 1 in source text.")

    return text[match.start():].strip() + "\n"


def chronological_split(
    text: str,
    ratio: float = TRAIN_RATIO,
) -> tuple[str, str]:

    if not 0.0 < ratio < 1.0:
        raise ValueError("Split ratio must be between 0 and 1.")

    if len(text) < 2:
        raise ValueError("Text is too short to split.")

    split_index = int(len(text) * ratio)

    newline_index = text.find("\n", split_index)

    if newline_index != -1 and newline_index + 1 < len(text):
        split_index = newline_index + 1

    train_text = text[:split_index]
    validation_text = text[split_index:]

    if not train_text or not validation_text:
        raise ValueError("Invalid training/validation split.")

    return train_text, validation_text


def prepare_dataset() -> None:

    if not RAW_PATH.is_file():
        raise FileNotFoundError(f"Dataset missing: {RAW_PATH}")

    print("=" * 55)
    print("MINIGPT DATASET PREPARATION")
    print("=" * 55)

    # 1. Load the original UTF-8 source.
    raw_bytes = RAW_PATH.read_bytes()
    raw_hash = calculate_sha256(RAW_PATH)

    raw_text = raw_bytes.decode("utf-8-sig")

    print(f"Original file size: {len(raw_bytes):,} bytes")

    # 2. Extract the actual play.
    play_text = extract_play_text(raw_text)

    print(f"Extracted play: {len(play_text):,} characters")

    # 3. Split chronologically before tokenization.
    train_text, validation_text = chronological_split(play_text)

    actual_ratio = len(train_text) / len(play_text)

    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(validation_text):,}")
    print(f"Training proportion: {actual_ratio:.2%}")

    # 4. Fit vocabulary on training data only.
    tokenizer = CharacterTokenizer()
    tokenizer.fit(train_text)

    # 5. Encode each split independently.
    train_ids = torch.tensor(
        tokenizer.encode(train_text),
        dtype=torch.long,
    )

    validation_ids = torch.tensor(
        tokenizer.encode(validation_text),
        dtype=torch.long,
    )

    unknown_characters = sorted(
        set(validation_text) - set(train_text)
    )

    # 6. Create processed-data directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 7. Save processed text locally.
    (OUTPUT_DIR / "train.txt").write_text(
        train_text,
        encoding="utf-8",
    )

    (OUTPUT_DIR / "validation.txt").write_text(
        validation_text,
        encoding="utf-8",
    )

    # 8. Save tokenized tensors.
    torch.save(train_ids, OUTPUT_DIR / "train.pt")
    torch.save(validation_ids, OUTPUT_DIR / "validation.pt")

    # 9. Save vocabulary.
    tokenizer.save(OUTPUT_DIR / "tokenizer.json")

    # 10. Record provenance and experiment metadata.
    metadata = {
        "dataset": "Hamlet",
        "author": "William Shakespeare",
        "source": "Folger Shakespeare Library",
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "raw_file_sha256": raw_hash,
        "encoding": "UTF-8",
        "tokenization": "Character-level",
        "preprocessing": {
            "start_marker": "ACT 1",
            "line_endings": "LF",
            "split": "Chronological",
            "requested_train_ratio": TRAIN_RATIO,
            "actual_train_ratio": actual_ratio,
            "vocabulary_fitted_on": "Training data only",
        },
        "statistics": {
            "original_characters": len(raw_text),
            "play_characters": len(play_text),
            "training_characters": len(train_text),
            "validation_characters": len(validation_text),
            "vocabulary_size": tokenizer.vocab_size,
            "unknown_validation_characters": unknown_characters,
            "unknown_character_count": len(unknown_characters),
        },
    }

    with (OUTPUT_DIR / "metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("-" * 55)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Unknown validation characters: {len(unknown_characters)}")
    print("-" * 55)

    print("Generated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {path.name}")

    print("=" * 55)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    prepare_dataset()
