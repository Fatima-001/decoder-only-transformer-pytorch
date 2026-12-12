
"""Extend training of the selected B2 Transformer to 5,000 steps."""

import json
import time
from pathlib import Path

import torch

import training.run_experiments as runner


ROOT = runner.ROOT
DATA_DIR = runner.DATA_DIR

CHECKPOINT_DIR = ROOT / "checkpoints" / "extended_model_5000"
RESULTS_DIR = ROOT / "experiments" / "results" / "extended_model_5000"

SEED = 42
TRAINING_STEPS = 5000
EVALUATION_INTERVAL = 500


def main():

    print("=" * 68)
    print("MINIGPT EXTENDED B2 MODEL TRAINING")
    print("=" * 68)

    experiment = next(
        (
            item for item in runner.EXPERIMENTS
            if item["name"] == "B2_large_embedding"
        ),
        None,
    )

    if experiment is None:
        raise ValueError("B2 architecture was not found.")

    # Protect previously completed extended training results.
    checkpoint_path = (
        CHECKPOINT_DIR / "B2_large_embedding_best.pt"
    )

    metrics_path = (
        RESULTS_DIR / "B2_large_embedding_metrics.json"
    )

    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "Extended-model output already exists. "
            "Preserve or inspect that output before running again:\n"
            f"{CHECKPOINT_DIR}\n{RESULTS_DIR}"
        )

    config = runner.BASE_CONFIG.copy()

    config.update({
        "seed": SEED,
        "max_steps": TRAINING_STEPS,
        "eval_interval": EVALUATION_INTERVAL,
    })

    torch.set_num_threads(config["cpu_threads"])

    # Load prepared data.
    train_path = DATA_DIR / "train.pt"
    validation_path = DATA_DIR / "validation.pt"
    tokenizer_path = DATA_DIR / "tokenizer.json"

    for path in (train_path, validation_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(path)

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

    from models.tokenizer import CharacterTokenizer

    tokenizer = CharacterTokenizer.load(tokenizer_path)

    print("\nDataset loaded.")
    print("Vocabulary:", tokenizer.vocab_size)
    print("Training characters:", f"{train_data.numel():,}")
    print("Validation characters:", f"{validation_data.numel():,}")

    print("\nSelected architecture:")
    print("Embedding dimension:", experiment["d_model"])
    print("Attention heads:", experiment["num_heads"])
    print("Transformer layers:", experiment["num_layers"])
    print("Training steps:", TRAINING_STEPS)
    print("Random seed:", SEED)

    # Use the same batch-generation procedure and seed as
    # the original 1,500-step B2 run.
    print("\nPreparing 5,000 training batches...")

    training_batches = runner.make_training_batches(
        data=train_data,
        batch_size=config["batch_size"],
        block_size=config["block_size"],
        steps=TRAINING_STEPS,
        seed=SEED + 100,
    )

    evaluation_batches = {
        "train": runner.make_eval_batches(
            train_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=SEED + 1,
        ),

        "validation": runner.make_eval_batches(
            validation_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=SEED + 2,
        ),
    }

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    original_checkpoint_dir = runner.CHECKPOINT_DIR
    original_results_dir = runner.RESULTS_DIR

    start_time = time.perf_counter()

    try:
        runner.CHECKPOINT_DIR = CHECKPOINT_DIR
        runner.RESULTS_DIR = RESULTS_DIR

        result = runner.run_experiment(
            experiment=experiment,
            base_config=config,
            train_data=train_data,
            validation_data=validation_data,
            tokenizer=tokenizer,
            training_batches=training_batches,
            evaluation_batches=evaluation_batches,
        )

    finally:
        runner.CHECKPOINT_DIR = original_checkpoint_dir
        runner.RESULTS_DIR = original_results_dir

    elapsed = time.perf_counter() - start_time

    # Verify that the best checkpoint exists and is loadable.
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Expected checkpoint not found: {checkpoint_path}"
        )

    saved = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if saved["model_config"] != result["model_config"]:
        raise ValueError("Checkpoint model configuration mismatch.")

    metadata = {
        "experiment": "B2_large_embedding",
        "training_steps": TRAINING_STEPS,
        "random_seed": SEED,
        "model_config": result["model_config"],
        "training_config": result["training_config"],
        "parameter_count": result["parameter_count"],
        "best_checkpoint_step": result["best_checkpoint_step"],
        "best_validation_loss": result["best_validation_loss"],
        "best_validation_perplexity": result["best_validation_perplexity"],
        "training_seconds": result["total_training_seconds"],
        "script_elapsed_seconds": elapsed,
        "checkpoint": str(checkpoint_path),
        "purpose": (
            "Investigate whether extending training improves "
            "validation performance and generated text quality."
        ),
    }

    metadata_path = RESULTS_DIR / "extended_model_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("EXTENDED TRAINING COMPLETED")
    print("=" * 68)

    print("Parameters:", f"{result['parameter_count']:,}")
    print("Best step:", result["best_checkpoint_step"])
    print("Best validation loss:", f"{result['best_validation_loss']:.4f}")
    print("Best perplexity:", f"{result['best_validation_perplexity']:.2f}")
    print("Training time:", f"{result['total_training_seconds']:.2f}s")

    print("\nCheckpoint:", checkpoint_path)
    print("Results:", RESULTS_DIR)
    print("Metadata:", metadata_path)

    print("=" * 68)


if __name__ == "__main__":
    main()
