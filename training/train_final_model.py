
"""Train the selected MiniGPT B2 architecture as the final research model."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import training.run_experiments as runner
from models.tokenizer import CharacterTokenizer


ROOT = runner.ROOT
DATA_DIR = runner.DATA_DIR

CHECKPOINT_DIR = ROOT / "checkpoints" / "final_model"
RESULTS_DIR = ROOT / "experiments" / "results" / "final_model"

SEED = 42
TRAINING_STEPS = 1500
EVALUATION_INTERVAL = 150


def load_data():
    """Load the existing prepared dataset and tokenizer."""

    train_path = DATA_DIR / "train.pt"
    validation_path = DATA_DIR / "validation.pt"
    tokenizer_path = DATA_DIR / "tokenizer.json"

    for path in (train_path, validation_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required project file not found: {path}"
            )

    train_data = torch.load(
        train_path,
        map_location="cpu",
        weights_only=True,
    )

    validation_data = torch.load(
        validation_path,
        map_location="cpu",
        weights_only=True,
    )

    tokenizer = CharacterTokenizer.load(
        tokenizer_path
    )

    return train_data, validation_data, tokenizer


def main():

    print("=" * 68)
    print("MINIGPT FINAL MODEL TRAINING")
    print("=" * 68)

    # --------------------------------------------------------
    # Select the architecture identified by the experiments
    # --------------------------------------------------------

    selected_experiment = next(
        (
            experiment
            for experiment in runner.EXPERIMENTS
            if experiment["name"] == "B2_large_embedding"
        ),
        None,
    )

    if selected_experiment is None:
        raise ValueError(
            "B2_large_embedding was not found in the experiment list."
        )

    config = runner.BASE_CONFIG.copy()

    config["seed"] = SEED
    config["max_steps"] = TRAINING_STEPS
    config["eval_interval"] = EVALUATION_INTERVAL

    torch.set_num_threads(
        config["cpu_threads"]
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        CHECKPOINT_DIR / "B2_large_embedding_best.pt"
    )

    if checkpoint_path.exists():
        raise FileExistsError(
            f"A final-model checkpoint already exists: "
            f"{checkpoint_path}\n"
            "This script will not overwrite an existing final model. "
            "Inspect or preserve the existing results before running again."
        )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nLoading prepared dataset...")

    train_data, validation_data, tokenizer = load_data()

    print("Vocabulary:", tokenizer.vocab_size)

    print(
        "Training characters:",
        f"{train_data.numel():,}",
    )

    print(
        "Validation characters:",
        f"{validation_data.numel():,}",
    )

    # --------------------------------------------------------
    # Prepare reproducible training batches
    # --------------------------------------------------------

    print("\nPreparing training batches...")

    training_batches = runner.make_training_batches(
        data=train_data,
        batch_size=config["batch_size"],
        block_size=config["block_size"],
        steps=config["max_steps"],
        seed=config["seed"] + 100,
    )

    # --------------------------------------------------------
    # Prepare fixed evaluation batches
    # --------------------------------------------------------

    print("Preparing fixed evaluation batches...")

    evaluation_batches = {

        "train": runner.make_eval_batches(
            train_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=config["seed"] + 1,
        ),

        "validation": runner.make_eval_batches(
            validation_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=config["seed"] + 2,
        ),

    }

    # --------------------------------------------------------
    # Configure dedicated output directories
    # --------------------------------------------------------

    original_checkpoint_dir = runner.CHECKPOINT_DIR
    original_results_dir = runner.RESULTS_DIR

    runner.CHECKPOINT_DIR = CHECKPOINT_DIR
    runner.RESULTS_DIR = RESULTS_DIR

    # --------------------------------------------------------
    # Train the selected architecture
    # --------------------------------------------------------

    print("\nSelected architecture:")
    print("Embedding dimension:", selected_experiment["d_model"])
    print("Attention heads:", selected_experiment["num_heads"])
    print("Transformer layers:", selected_experiment["num_layers"])
    print("Training steps:", config["max_steps"])
    print("Random seed:", config["seed"])

    start_time = time.perf_counter()

    try:

        result = runner.run_experiment(
            experiment=selected_experiment,
            base_config=config,
            train_data=train_data,
            validation_data=validation_data,
            tokenizer=tokenizer,
            training_batches=training_batches,
            evaluation_batches=evaluation_batches,
        )

    finally:

        # Restore the original experiment directories.
        runner.CHECKPOINT_DIR = original_checkpoint_dir
        runner.RESULTS_DIR = original_results_dir

    total_elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Save final model metadata
    # --------------------------------------------------------

    metadata = {

        "project": "MiniGPT Studio",

        "training_stage": "Final selected architecture",

        "selected_experiment": selected_experiment["name"],

        "selection_basis": (
            "Lowest mean validation loss across three random seeds "
            "in the seven-configuration architecture screening."
        ),

        "model_config": result["model_config"],

        "training_config": result["training_config"],

        "parameter_count": result["parameter_count"],

        "best_checkpoint_step": result["best_checkpoint_step"],

        "best_validation_loss": result["best_validation_loss"],

        "best_validation_perplexity": (
            result["best_validation_perplexity"]
        ),

        "training_seconds": result["total_training_seconds"],

        "total_script_seconds": total_elapsed,

        "dataset": {
            "name": "Folger Shakespeare Library Hamlet",
            "training_characters": train_data.numel(),
            "validation_characters": validation_data.numel(),
            "vocabulary_size": tokenizer.vocab_size,
            "split": "Chronological 90/10 split",
        },

        "checkpoint_path": str(checkpoint_path),

        "metrics_path": str(
            RESULTS_DIR / "B2_large_embedding_metrics.json"
        ),

        "sample_path": str(
            RESULTS_DIR / "B2_large_embedding_sample.txt"
        ),

    }

    metadata_path = (
        RESULTS_DIR / "final_model_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Verify final checkpoint
    # --------------------------------------------------------

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Training completed, but the expected checkpoint "
            f"was not found: {checkpoint_path}"
        )

    saved_checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if saved_checkpoint["model_config"] != result["model_config"]:
        raise ValueError(
            "Saved checkpoint configuration does not match "
            "the selected architecture."
        )

    print("\n" + "=" * 68)
    print("FINAL MODEL TRAINING COMPLETED")
    print("=" * 68)

    print("Architecture: B2_large_embedding")

    print(
        "Trainable parameters:",
        f"{result['parameter_count']:,}",
    )

    print(
        "Best checkpoint step:",
        result["best_checkpoint_step"],
    )

    print(
        "Best validation loss:",
        f"{result['best_validation_loss']:.4f}",
    )

    print(
        "Best validation perplexity:",
        f"{result['best_validation_perplexity']:.2f}",
    )

    print(
        "Training time:",
        f"{result['total_training_seconds']:.2f} seconds",
    )

    print("\nCheckpoint:", checkpoint_path)

    print("Metrics:", RESULTS_DIR / "B2_large_embedding_metrics.json")

    print("Generated sample:", RESULTS_DIR / "B2_large_embedding_sample.txt")

    print("Metadata:", metadata_path)

    print("=" * 68)


if __name__ == "__main__":
    main()
