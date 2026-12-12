
"""Evaluate the extended WikiText-2 model on validation and test splits."""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models.transformer import DecoderOnlyTransformer


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "wikitext2" / "processed"

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "wikitext2_extended_5000"
    / "wikitext2_B2_extended_5000_best.pt"
)

RESULTS_DIR = (
    ROOT / "experiments" / "results"
    / "wikitext2_extended_5000"
)

OUTPUT_JSON = RESULTS_DIR / "heldout_evaluation.json"
OUTPUT_TEXT = RESULTS_DIR / "heldout_evaluation.txt"

BATCH_SIZE = 16
EVALUATION_BATCHES = 128
EVALUATION_SEED = 2026


def create_fixed_batches(data, block_size, batches, seed):
    """Create reproducible random evaluation windows."""

    if data.ndim != 1:
        raise ValueError("Evaluation data must be one-dimensional.")

    if data.numel() <= block_size:
        raise ValueError("Evaluation dataset is too short.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    starts = torch.randint(
        low=0,
        high=data.numel() - block_size,
        size=(batches, BATCH_SIZE),
        generator=generator,
    )

    offsets = torch.arange(block_size).view(1, 1, -1)

    positions = starts.unsqueeze(-1) + offsets

    x_batches = data[positions]
    y_batches = data[positions + 1]

    return x_batches, y_batches


def evaluate_split(model, data, split_name, block_size, seed):
    """Measure next-character prediction loss on a dataset split."""

    x_batches, y_batches = create_fixed_batches(
        data=data,
        block_size=block_size,
        batches=EVALUATION_BATCHES,
        seed=seed,
    )

    total_loss = 0.0
    total_valid_targets = 0
    unknown_targets = 0
    unknown_context_tokens = 0

    model.eval()

    started = time.perf_counter()

    for batch_index in range(EVALUATION_BATCHES):

        x = x_batches[batch_index]
        y = y_batches[batch_index]

        unknown_targets += int((y == 0).sum().item())
        unknown_context_tokens += int((x == 0).sum().item())

        with torch.inference_mode():

            logits, _ = model(x, y)

            # ID zero represents [UNK]. It was not observed
            # during training, so exclude unknown targets
            # from the measured cross-entropy.
            batch_loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                y.reshape(-1),
                ignore_index=0,
                reduction="sum",
            )

        valid_targets = int((y != 0).sum().item())

        total_loss += batch_loss.item()
        total_valid_targets += valid_targets

    if total_valid_targets == 0:
        raise ValueError(
            f"No valid prediction targets in {split_name}."
        )

    mean_loss = total_loss / total_valid_targets
    perplexity = math.exp(mean_loss)

    elapsed = time.perf_counter() - started

    return {

        "split": split_name,

        "evaluation_method": (
            "128 fixed-seed random batches sampled from "
            "the official dataset split."
        ),

        "batches": EVALUATION_BATCHES,

        "batch_size": BATCH_SIZE,

        "context_length": block_size,

        "sampled_prediction_positions": (
            EVALUATION_BATCHES * BATCH_SIZE * block_size
        ),

        "valid_prediction_targets": total_valid_targets,

        "unknown_target_positions": unknown_targets,

        "unknown_context_positions": unknown_context_tokens,

        "mean_cross_entropy": mean_loss,

        "perplexity": perplexity,

        "evaluation_seconds": elapsed,

    }


def main():

    print("=" * 68)
    print("WIKITEXT-2 HELD-OUT EVALUATION")
    print("=" * 68)

    torch.set_num_threads(2)

    required_files = [
        CHECKPOINT_PATH,
        DATA_DIR / "validation.pt",
        DATA_DIR / "test.pt",
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("\nLoading final WikiText-2 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = DecoderOnlyTransformer(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    block_size = model.block_size

    print("Checkpoint step:", checkpoint["step"])
    print("Validation loss at checkpoint:", checkpoint["validation_loss"])
    print("Parameters:", checkpoint["parameter_count"])
    print("Vocabulary:", model.vocab_size)
    print("Context length:", block_size)

    validation_data = torch.load(
        DATA_DIR / "validation.pt",
        map_location="cpu",
        weights_only=True,
    )

    test_data = torch.load(
        DATA_DIR / "test.pt",
        map_location="cpu",
        weights_only=True,
    )

    print("\nValidation characters:", f"{validation_data.numel():,}")
    print("Test characters:", f"{test_data.numel():,}")

    print("\nTest split has not been used for training.")

    # --------------------------------------------------------
    # Evaluate validation data with a larger sample
    # --------------------------------------------------------

    print("\nEvaluating validation split...")

    validation_results = evaluate_split(
        model,
        validation_data,
        "validation",
        block_size,
        EVALUATION_SEED,
    )

    # --------------------------------------------------------
    # Evaluate the official test split
    # --------------------------------------------------------

    print("\nEvaluating official test split...")

    test_results = evaluate_split(
        model,
        test_data,
        "test",
        block_size,
        EVALUATION_SEED + 1,
    )

    report = {

        "model": "WikiText-2 B2 Transformer",

        "checkpoint": str(CHECKPOINT_PATH),

        "checkpoint_step": checkpoint["step"],

        "model_config": checkpoint["model_config"],

        "checkpoint_validation_loss": checkpoint["validation_loss"],

        "evaluation": {
            "method": "Fixed-seed random-window evaluation",
            "batches": EVALUATION_BATCHES,
            "batch_size": BATCH_SIZE,
            "test_split_used_for_training": False,
            "unknown_target_policy": (
                "Ignore [UNK] targets in cross-entropy because "
                "the unknown token was absent from training data. "
                "Report their count separately."
            ),
        },

        "validation_results": validation_results,

        "test_results": test_results,

        "limitations": [
            "Evaluation uses random sampled windows, not every character.",
            "Unknown target tokens are excluded from cross-entropy.",
            "Unknown context tokens are counted and reported.",
            "This evaluates next-character prediction, not semantic understanding.",
        ],

    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    with OUTPUT_TEXT.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "WIKITEXT-2 HELD-OUT EVALUATION\n"
            + "=" * 60
            + "\n\n"
        )

        file.write(
            f"Checkpoint step: {checkpoint['step']}\n"
        )

        file.write(
            f"Checkpoint validation loss: "
            f"{checkpoint['validation_loss']:.6f}\n\n"
        )

        for result in (
            validation_results,
            test_results,
        ):

            file.write(
                f"{result['split'].upper()} RESULTS\n"
            )

            file.write(
                f"Mean cross-entropy: "
                f"{result['mean_cross_entropy']:.6f}\n"
            )

            file.write(
                f"Perplexity: {result['perplexity']:.6f}\n"
            )

            file.write(
                f"Valid prediction targets: "
                f"{result['valid_prediction_targets']:,}\n"
            )

            file.write(
                f"Unknown targets: "
                f"{result['unknown_target_positions']:,}\n"
            )

            file.write(
                f"Unknown context tokens: "
                f"{result['unknown_context_positions']:,}\n\n"
            )

    print("\n" + "=" * 68)
    print("HELD-OUT EVALUATION COMPLETED")
    print("=" * 68)

    for result in (
        validation_results,
        test_results,
    ):

        print(f"\n{result['split'].upper()}")

        print(
            "Mean loss:",
            f"{result['mean_cross_entropy']:.4f}",
        )

        print(
            "Perplexity:",
            f"{result['perplexity']:.2f}",
        )

        print(
            "Valid predictions:",
            f"{result['valid_prediction_targets']:,}",
        )

        print(
            "Unknown targets:",
            result["unknown_target_positions"],
        )

        print(
            "Unknown context tokens:",
            result["unknown_context_positions"],
        )

    print("\nJSON:", OUTPUT_JSON)
    print("Report:", OUTPUT_TEXT)

    print("\nThe trained checkpoint was not modified.")

    print("=" * 68)


if __name__ == "__main__":
    main()
