
"""Prepare WikiText-2 raw for character-level Transformer training.

Preserves the official train, validation, and test splits.
Does not modify the original Hamlet dataset or tokenizer.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

from models.tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]

DOWNLOAD_DIR = ROOT / "data" / "wikitext2" / "downloads"

OUTPUT_DIR = ROOT / "data" / "wikitext2" / "processed"

SPLITS = {
    "train": {
        "filename": "train.parquet",
        "rows": 36718,
        "sha256": (
            "e83889baabc497075506f91975be5fac"
            "0d45c5290b6b20582c8cd1e853d0c9f7"
        ),
    },
    "validation": {
        "filename": "validation.parquet",
        "rows": 3760,
        "sha256": (
            "204929b7ff9d6184953f867dedb860e4"
            "0aa69c078fc1e54b3baaa8fb28511c4c"
        ),
    },
    "test": {
        "filename": "test.parquet",
        "rows": 4358,
        "sha256": (
            "5f1bea067869d04849c0f975a2b29c4f"
            "f47d867f484f5010ea5e861eab246d91"
        ),
    },
}

DATASET_REVISION = (
    "b08601e04326c79dfdd32d625aee71d232d685c3"
)

SOURCE_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/"
    f"tree/{DATASET_REVISION}/wikitext-2-raw-v1"
)


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_downloads() -> None:
    """Verify the identity and integrity of all dataset files."""

    print("\nVerifying downloaded files...")

    for split_name, details in SPLITS.items():

        path = DOWNLOAD_DIR / details["filename"]

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = calculate_sha256(path)

        if actual_hash.lower() != details["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {split_name}.\n"
                f"Expected: {details['sha256']}\n"
                f"Actual:   {actual_hash}"
            )

        file_info = pq.ParquetFile(path)

        actual_rows = file_info.metadata.num_rows

        if actual_rows != details["rows"]:
            raise ValueError(
                f"Unexpected row count for {split_name}: "
                f"{actual_rows}"
            )

        if "text" not in file_info.schema_arrow.names:
            raise ValueError(
                f"Missing text column in {path}"
            )

        print(
            f"{split_name.capitalize()}: "
            f"checksum verified, {actual_rows:,} rows"
        )


def normalize_record(record: str) -> str:
    """Normalize line endings and preserve record boundaries."""

    record = record.replace("\r\n", "\n")
    record = record.replace("\r", "\n")

    # The source records commonly include their trailing newline.
    # Empty records represent blank lines and must contribute
    # a newline when reconstructing the original text stream.
    if not record.endswith("\n"):
        record += "\n"

    return record


def reconstruct_split(records: list[str]) -> tuple[str, dict]:
    """Reconstruct text from the ordered Parquet records."""

    parts = []

    empty_records = 0
    records_missing_final_newline = 0

    for index, record in enumerate(records):

        if not isinstance(record, str):
            raise TypeError(
                f"Record {index} is not a string."
            )

        if record == "":
            empty_records += 1

        normalized = record.replace("\r\n", "\n").replace(
            "\r", "\n"
        )

        if not normalized.endswith("\n"):
            records_missing_final_newline += 1

        parts.append(
            normalize_record(normalized)
        )

    text = "".join(parts)

    if not text.strip():
        raise ValueError("Reconstructed text is empty.")

    statistics = {
        "record_count": len(records),
        "empty_records": empty_records,
        "records_requiring_newline": (
            records_missing_final_newline
        ),
        "reconstructed_characters": len(text),
    }

    return text, statistics


def encode_split(
    text: str,
    tokenizer: CharacterTokenizer,
    split_name: str,
):
    """Encode text and report characters missing from training vocabulary."""

    unknown_counts = Counter(
        character
        for character in text
        if character not in tokenizer.stoi
    )

    token_ids = tokenizer.encode(text)

    tensor = torch.tensor(
        token_ids,
        dtype=torch.long,
    )

    unknown_details = [
        {
            "character": character,
            "code_point": f"U+{ord(character):04X}",
            "count": count,
        }
        for character, count in sorted(
            unknown_counts.items(),
            key=lambda item: ord(item[0]),
        )
    ]

    print(f"\n{split_name.capitalize()} encoding:")
    print(f"Characters: {len(text):,}")
    print(f"Encoded tokens: {tensor.numel():,}")
    print(f"Unique unknown characters: {len(unknown_counts)}")
    print(
        "Total unknown occurrences:",
        sum(unknown_counts.values()),
    )

    return tensor, unknown_details


def read_parquet_splits():
    """Read and reconstruct all three official dataset splits."""

    texts = {}
    reconstruction_statistics = {}

    for split_name, details in SPLITS.items():

        path = DOWNLOAD_DIR / details["filename"]

        print(
            f"\nReading {split_name} dataset..."
        )

        table = pq.read_table(
            path,
            columns=["text"],
        )

        records = table.column("text").to_pylist()

        if len(records) != details["rows"]:
            raise ValueError(
                f"Unexpected row count for {split_name}."
            )

        text, stats = reconstruct_split(records)

        texts[split_name] = text
        reconstruction_statistics[split_name] = stats

        print(
            "Reconstructed characters:",
            f"{len(text):,}",
        )

        print(
            "Empty records:",
            stats["empty_records"],
        )

    return texts, reconstruction_statistics


def prepare_dataset() -> None:

    print("=" * 68)
    print("WIKITEXT-2 CHARACTER-LEVEL DATA PREPARATION")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. Verify original Parquet downloads
    # --------------------------------------------------------

    verify_downloads()

    # --------------------------------------------------------
    # 2. Reconstruct official splits
    # --------------------------------------------------------

    texts, reconstruction_statistics = read_parquet_splits()

    train_text = texts["train"]
    validation_text = texts["validation"]
    test_text = texts["test"]

    # --------------------------------------------------------
    # 3. Fit vocabulary on training text only
    # --------------------------------------------------------

    print("\nFitting character tokenizer on training split...")

    tokenizer = CharacterTokenizer()

    tokenizer.fit(train_text)

    print(
        "Vocabulary size:",
        tokenizer.vocab_size,
    )

    # --------------------------------------------------------
    # 4. Encode each split independently
    # --------------------------------------------------------

    encoded = {}
    unknown_statistics = {}

    for split_name, text in texts.items():

        tensor, unknown_details = encode_split(
            text,
            tokenizer,
            split_name,
        )

        encoded[split_name] = tensor

        unknown_statistics[split_name] = {
            "unique_unknown_characters": len(unknown_details),
            "unknown_details": unknown_details,
            "total_unknown_occurrences": int(
                tensor.eq(0).sum().item()
            ),
        }

    # --------------------------------------------------------
    # 5. Save separate processed dataset
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name, text in texts.items():

        text_path = OUTPUT_DIR / f"{split_name}.txt"

        tensor_path = OUTPUT_DIR / f"{split_name}.pt"

        text_path.write_text(
            text,
            encoding="utf-8",
        )

        torch.save(
            encoded[split_name],
            tensor_path,
        )

        print(
            f"\nSaved {split_name} text and tensor."
        )

    tokenizer_path = OUTPUT_DIR / "tokenizer.json"

    tokenizer.save(tokenizer_path)

    # --------------------------------------------------------
    # 6. Save full provenance and dataset metadata
    # --------------------------------------------------------

    metadata = {

        "dataset": "WikiText-2",

        "subset": "wikitext-2-raw-v1",

        "publisher": "Salesforce AI Research",

        "source_url": SOURCE_URL,

        "repository_revision": DATASET_REVISION,

        "source_file_sha256": {
            split_name: details["sha256"]
            for split_name, details in SPLITS.items()
        },

        "license_metadata_tags": [
            "CC BY-SA 3.0",
            "GFDL",
        ],

        "license_statement_in_readme": (
            "CC BY-SA 4.0"
        ),

        "license_note": (
            "The upstream repository metadata and README contain "
            "different license declarations. Review the upstream "
            "dataset license terms before redistribution."
        ),

        "original_paper": "Pointer Sentinel Mixture Models",

        "authors": [
            "Stephen Merity",
            "Caiming Xiong",
            "James Bradbury",
            "Richard Socher",
        ],

        "paper_url": (
            "https://arxiv.org/abs/1609.07843"
        ),

        "tokenization": "Character-level",

        "vocabulary_fitted_on": "Training split only",

        "split_method": (
            "Official train, validation, and test splits. "
            "No custom random split."
        ),

        "reconstruction_method": (
            "Parquet text records kept in original order. "
            "Existing line endings preserved. Empty or "
            "unterminated records receive one LF newline."
        ),

        "statistics": {

            "vocabulary_size": tokenizer.vocab_size,

            "training_characters": len(train_text),

            "validation_characters": len(validation_text),

            "test_characters": len(test_text),

            "reconstruction": reconstruction_statistics,

            "unknown_characters": unknown_statistics,

        },

    }

    metadata_path = OUTPUT_DIR / "metadata.json"

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # 7. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("WIKITEXT-2 PREPARATION COMPLETED")
    print("=" * 68)

    print(
        "Training characters:",
        f"{len(train_text):,}",
    )

    print(
        "Validation characters:",
        f"{len(validation_text):,}",
    )

    print(
        "Test characters:",
        f"{len(test_text):,}",
    )

    print(
        "Vocabulary size:",
        tokenizer.vocab_size,
    )

    print(
        "\nOutput directory:",
        OUTPUT_DIR,
    )

    print(
        "Tokenizer:",
        tokenizer_path,
    )

    print(
        "Metadata:",
        metadata_path,
    )

    print("=" * 68)

    if any(
        stats["total_unknown_occurrences"] > 0
        for stats in unknown_statistics.values()
    ):
        print(
            "\nWARNING: Some validation/test characters "
            "are outside the training vocabulary. "
            "They have been encoded as [UNK]."
        )


if __name__ == "__main__":
    prepare_dataset()
