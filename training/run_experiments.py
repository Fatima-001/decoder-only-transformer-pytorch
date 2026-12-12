
"""
MiniGPT Architecture Experiment Runner
=======================================

Runs controlled experiments on the custom decoder-only Transformer.

Research question:
How do attention head count, embedding dimension, and Transformer
depth influence language-modeling performance and computational cost?

Experiment design:
    Baseline: 64 dimensions, 4 heads, 2 layers
    A1:       64 dimensions, 2 heads, 2 layers
    A2:       64 dimensions, 8 heads, 2 layers
    B1:       32 dimensions, 4 heads, 2 layers
    B2:       96 dimensions, 4 heads, 2 layers
    C1:       64 dimensions, 4 heads, 1 layer
    C2:       64 dimensions, 4 heads, 3 layers

All experiments use:
    - Identical training data
    - Identical pre-generated training batches
    - Identical fixed evaluation batches
    - Identical training budget
    - Identical optimizer settings
    - Identical random seed

Run:
    python -m training.run_experiments
"""

import csv
import json
import math
import random
import time

from pathlib import Path

import torch

from models.tokenizer import CharacterTokenizer
from models.transformer import DecoderOnlyTransformer

from training.train import make_eval_batches, estimate_loss


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "architecture_screening"
)

RESULTS_DIR = (
    ROOT / "experiments" / "results"
    / "architecture_screening"
)


# ============================================================
# 2. SHARED EXPERIMENT CONFIGURATION
# ============================================================

BASE_CONFIG = {
    "seed": 42,

    "block_size": 96,

    "batch_size": 16,

    "dropout": 0.1,

    "learning_rate": 3e-4,

    "weight_decay": 0.01,

    "max_steps": 750,

    "eval_interval": 150,

    "eval_iters": 16,

    "gradient_clip": 1.0,

    "cpu_threads": 2,

    "generation_tokens": 120,

    "generation_temperature": 0.8,

    "generation_top_k": 10,
}


# ============================================================
# 3. ARCHITECTURAL EXPERIMENTS
# ============================================================

EXPERIMENTS = [
    {
        "name": "baseline",
        "description": "Reference architecture",
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 2,
    },
    {
        "name": "A1_fewer_heads",
        "description": "Reduced attention head count",
        "d_model": 64,
        "num_heads": 2,
        "num_layers": 2,
    },
    {
        "name": "A2_more_heads",
        "description": "Increased attention head count",
        "d_model": 64,
        "num_heads": 8,
        "num_layers": 2,
    },
    {
        "name": "B1_small_embedding",
        "description": "Reduced embedding dimension",
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 2,
    },
    {
        "name": "B2_large_embedding",
        "description": "Increased embedding dimension",
        "d_model": 96,
        "num_heads": 4,
        "num_layers": 2,
    },
    {
        "name": "C1_shallow",
        "description": "Single Transformer block",
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 1,
    },
    {
        "name": "C2_deep",
        "description": "Three Transformer blocks",
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 3,
    },
]


# ============================================================
# 4. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducible initialization."""

    random.seed(seed)

    torch.manual_seed(seed)


# ============================================================
# 5. PRE-GENERATE IDENTICAL TRAINING BATCHES
# ============================================================

def make_training_batches(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    steps: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pre-generate training examples for all configurations.

    This ensures that every architectural configuration
    receives exactly the same sequence of training batches.

    A separate random generator prevents batch preparation
    from changing model initialization randomness.
    """

    if data.ndim != 1:
        raise ValueError(
            "Training data must be one-dimensional."
        )

    if batch_size <= 0 or block_size <= 0 or steps <= 0:
        raise ValueError(
            "Batch size, block size and steps must be positive."
        )

    if data.numel() <= block_size:
        raise ValueError(
            "Dataset is too short for the context length."
        )

    generator = torch.Generator(device="cpu")

    generator.manual_seed(seed)

    starts = torch.randint(
        low=0,
        high=data.numel() - block_size,
        size=(steps, batch_size),
        generator=generator,
    )

    offsets = torch.arange(
        block_size
    ).view(1, 1, -1)

    positions = starts.unsqueeze(-1) + offsets

    x_batches = data[positions]

    y_batches = data[positions + 1]

    return x_batches, y_batches


# ============================================================
# 6. EXPERIMENT VALIDATION
# ============================================================

def validate_experiments() -> None:
    """Check architectural configurations before training."""

    names = set()

    for experiment in EXPERIMENTS:

        name = experiment["name"]

        if name in names:
            raise ValueError(
                f"Duplicate experiment name: {name}"
            )

        names.add(name)

        d_model = experiment["d_model"]

        num_heads = experiment["num_heads"]

        num_layers = experiment["num_layers"]

        if d_model <= 0 or num_heads <= 0 or num_layers <= 0:
            raise ValueError(
                f"Invalid architecture configuration: {name}"
            )

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_heads: {name}"
            )


# ============================================================
# 7. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    experiment: dict,
    base_config: dict,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    tokenizer: CharacterTokenizer,
    training_batches: tuple[torch.Tensor, torch.Tensor],
    evaluation_batches: dict,
) -> dict:
    """Train and evaluate one architectural configuration."""

    config = base_config.copy()

    config.update({
        key: experiment[key]
        for key in (
            "d_model",
            "num_heads",
            "num_layers",
        )
    })

    name = experiment["name"]

    set_seed(config["seed"])

    # --------------------------------------------------------
    # Construct model
    # --------------------------------------------------------

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": config["d_model"],
        "num_heads": config["num_heads"],
        "num_layers": config["num_layers"],
        "block_size": config["block_size"],
        "dropout": config["dropout"],
    }

    model = DecoderOnlyTransformer(
        **model_config
    )

    model.train()

    parameter_count = model.count_parameters()

    # --------------------------------------------------------
    # Configure optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    best_validation_loss = float("inf")

    best_step = 0

    records = []

    x_batches, y_batches = training_batches

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    start_time = time.perf_counter()

    print("\n" + "=" * 65)

    print(f"EXPERIMENT: {name}")

    print(experiment["description"])

    print(f"Embedding dimension: {config['d_model']}")

    print(f"Attention heads: {config['num_heads']}")

    print(f"Transformer layers: {config['num_layers']}")

    print(f"Trainable parameters: {parameter_count:,}")

    print("=" * 65)

    for step in range(1, config["max_steps"] + 1):

        model.train()

        # Use the same pre-generated training batch
        # for every experiment at the corresponding step.
        x = x_batches[step - 1]

        y = y_batches[step - 1]

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config["gradient_clip"],
        )

        optimizer.step()

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        should_evaluate = (
            step == 1
            or step % config["eval_interval"] == 0
            or step == config["max_steps"]
        )

        if should_evaluate:

            metrics = estimate_loss(
                model,
                train_data,
                validation_data,
                config["batch_size"],
                config["block_size"],
                config["eval_iters"],
                evaluation_batches=evaluation_batches,
            )

            elapsed = time.perf_counter() - start_time

            record = {
                "step": step,
                "train_loss": metrics["train"],
                "validation_loss": metrics["validation"],
                "validation_perplexity": (
                    metrics["validation_perplexity"]
                ),
                "elapsed_seconds": elapsed,
                "gradient_norm": float(grad_norm),
            }

            records.append(record)

            print(
                f"Step {step:4d} | "
                f"Train loss: {metrics['train']:.4f} | "
                f"Validation loss: {metrics['validation']:.4f} | "
                f"Perplexity: "
                f"{metrics['validation_perplexity']:.2f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Save best checkpoint.
            if metrics["validation"] < best_validation_loss:

                best_validation_loss = metrics["validation"]

                best_step = step

                CHECKPOINT_DIR.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": model_config,
                    "training_config": config,
                    "experiment_name": name,
                    "step": step,
                    "validation_loss": best_validation_loss,
                    "parameter_count": parameter_count,
                }

                torch.save(
                    checkpoint,
                    CHECKPOINT_DIR / f"{name}_best.pt",
                )

    total_time = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Reload best checkpoint
    # --------------------------------------------------------

    checkpoint_path = CHECKPOINT_DIR / f"{name}_best.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # Generate comparable text samples
    # --------------------------------------------------------

    prompt_text = "To be, or not to be"

    prompt_ids = tokenizer.encode(prompt_text)

    if any(token_id == 0 for token_id in prompt_ids):
        raise ValueError(
            "Generation prompt contains unknown characters."
        )

    prompt = torch.tensor(
        prompt_ids,
        dtype=torch.long,
    ).unsqueeze(0)

    # Keep generation random state separate.
    set_seed(config["seed"] + 1000)

    generated = model.generate(
        prompt,
        max_new_tokens=config["generation_tokens"],
        temperature=config["generation_temperature"],
        top_k=config["generation_top_k"],
    )

    generated_text = tokenizer.decode(
        generated[0].tolist()
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_tokens = (
        config["max_steps"]
        * config["batch_size"]
        * config["block_size"]
    )

    summary = {
        "experiment": name,
        "description": experiment["description"],
        "model_config": model_config,
        "training_config": config,
        "parameter_count": parameter_count,
        "total_training_seconds": total_time,
        "training_sequences_processed": processed_tokens,
        "effective_training_characters_per_second": (
            processed_tokens / total_time
        ),
        "best_checkpoint_step": best_step,
        "best_validation_loss": best_validation_loss,
        "best_validation_perplexity": math.exp(
            min(best_validation_loss, 50)
        ),
        "records": records,
    }

    metrics_path = RESULTS_DIR / f"{name}_metrics.json"

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    sample_path = RESULTS_DIR / f"{name}_sample.txt"

    sample_path.write_text(
        "MINIGPT ARCHITECTURE EXPERIMENT\n"
        f"Experiment: {name}\n"
        f"Prompt: {prompt_text}\n"
        f"Validation loss: {best_validation_loss:.6f}\n"
        f"Perplexity: {summary['best_validation_perplexity']:.4f}\n"
        "\n--- GENERATED TEXT ---\n\n"
        + generated_text,
        encoding="utf-8",
    )

    print("-" * 65)

    print(f"Experiment completed: {name}")

    print(f"Parameters: {parameter_count:,}")

    print(f"Best validation loss: {best_validation_loss:.4f}")

    print(
        "Best validation perplexity: "
        f"{summary['best_validation_perplexity']:.2f}"
    )

    print(f"Training time: {total_time:.2f} seconds")

    print(f"Metrics: {metrics_path}")

    print("-" * 65)

    # Release memory before creating the next model.
    del model
    del optimizer

    return summary


# ============================================================
# 8. SAVE COMPARISON TABLE
# ============================================================

def save_comparison(results: list[dict]) -> None:
    """Save the results of all architecture experiments."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison = []

    for result in results:

        comparison.append({

            "experiment": result["experiment"],

            "embedding_dimension": (
                result["model_config"]["d_model"]
            ),

            "attention_heads": (
                result["model_config"]["num_heads"]
            ),

            "transformer_layers": (
                result["model_config"]["num_layers"]
            ),

            "parameters": result["parameter_count"],

            "training_seconds": (
                result["total_training_seconds"]
            ),

            "validation_loss": (
                result["best_validation_loss"]
            ),

            "perplexity": (
                result["best_validation_perplexity"]
            ),

            "throughput_chars_per_second": (
                result["effective_training_characters_per_second"]
            ),

            "best_checkpoint_step": (
                result["best_checkpoint_step"]
            ),

        })

    csv_path = RESULTS_DIR / "architecture_comparison.csv"

    fieldnames = list(comparison[0].keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(comparison)

    json_path = RESULTS_DIR / "architecture_comparison.json"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=4,
        )

    print("\nARCHITECTURE COMPARISON")

    print(
        f"{'Experiment':<23}"
        f"{'Params':>12}"
        f"{'Val Loss':>12}"
        f"{'Perplexity':>13}"
        f"{'Seconds':>12}"
    )

    print("-" * 72)

    for row in comparison:

        print(
            f"{row['experiment']:<23}"
            f"{row['parameters']:>12,}"
            f"{row['validation_loss']:>12.4f}"
            f"{row['perplexity']:>13.2f}"
            f"{row['training_seconds']:>12.2f}"
        )

    print("\nComparison CSV:", csv_path)

    print("Comparison JSON:", json_path)


# ============================================================
# 9. RUN ALL EXPERIMENTS
# ============================================================

def main() -> None:

    print("=" * 65)

    print("MINIGPT ARCHITECTURAL EXPERIMENTS")

    print("=" * 65)

    validate_experiments()

    config = BASE_CONFIG.copy()

    torch.set_num_threads(
        config["cpu_threads"]
    )

    # --------------------------------------------------------
    # Load processed dataset
    # --------------------------------------------------------

    train_path = DATA_DIR / "train.pt"

    validation_path = DATA_DIR / "validation.pt"

    tokenizer_path = DATA_DIR / "tokenizer.json"

    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    if not validation_path.is_file():
        raise FileNotFoundError(validation_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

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

    print(f"Vocabulary: {tokenizer.vocab_size}")

    print(f"Training characters: {train_data.numel():,}")

    print(f"Validation characters: {validation_data.numel():,}")

    print(f"Number of configurations: {len(EXPERIMENTS)}")

    print(f"Steps per configuration: {config['max_steps']}")

    # --------------------------------------------------------
    # Pre-generate identical training batches
    # --------------------------------------------------------

    print("\nPreparing shared training batches...")

    training_batches = make_training_batches(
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

        "train": make_eval_batches(
            train_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=config["seed"] + 1,
        ),

        "validation": make_eval_batches(
            validation_data,
            config["batch_size"],
            config["block_size"],
            config["eval_iters"],
            seed=config["seed"] + 2,
        ),

    }

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------

    all_results = []

    overall_start = time.perf_counter()

    for index, experiment in enumerate(EXPERIMENTS, start=1):

        print(
            f"\nStarting experiment {index}/{len(EXPERIMENTS)}"
        )

        result = run_experiment(
            experiment=experiment,
            base_config=config,
            train_data=train_data,
            validation_data=validation_data,
            tokenizer=tokenizer,
            training_batches=training_batches,
            evaluation_batches=evaluation_batches,
        )

        all_results.append(result)

    total_experiment_time = (
        time.perf_counter() - overall_start
    )

    # --------------------------------------------------------
    # Save final comparison
    # --------------------------------------------------------

    save_comparison(all_results)

    print("\n" + "=" * 65)

    print("ALL ARCHITECTURAL EXPERIMENTS COMPLETED")

    print("=" * 65)

    print(f"Configurations completed: {len(all_results)}")

    print(
        f"Total execution time: "
        f"{total_experiment_time:.2f} seconds"
    )

    print("Results directory:", RESULTS_DIR)

    print("Checkpoint directory:", CHECKPOINT_DIR)

    print("=" * 65)


if __name__ == "__main__":

    main()
