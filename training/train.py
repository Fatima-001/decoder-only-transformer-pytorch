
"""
MiniGPT Training Pipeline
=========================

Architecture:
    Custom decoder-only Transformer implemented using PyTorch.

Dataset:
    Hamlet - Folger Shakespeare Library.

Task:
    Character-level autoregressive next-token prediction.

Features:
    - Reproducible training
    - Fixed evaluation batches
    - AdamW optimization
    - Gradient clipping
    - Validation loss and perplexity
    - Best-model checkpointing
    - Autoregressive text generation
    - Experiment metadata and metrics

Run:
    python -m training.train

All reported results are generated from actual model runs.
"""

import json
import math
import random
import time

from pathlib import Path

import torch

from models.tokenizer import CharacterTokenizer
from models.transformer import DecoderOnlyTransformer


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

CHECKPOINT_DIR = ROOT / "checkpoints"

RESULTS_DIR = ROOT / "experiments" / "results"


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CONFIG = {
    "experiment_name": "baseline_1500_fixed_eval",

    "seed": 42,

    "d_model": 64,
    "num_heads": 4,
    "num_layers": 2,

    "block_size": 96,
    "batch_size": 16,

    "dropout": 0.1,

    "learning_rate": 3e-4,
    "weight_decay": 0.01,

    "max_steps": 1500,

    "eval_interval": 150,
    "eval_iters": 16,

    "gradient_clip": 1.0,

    "cpu_threads": 2,
}


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)

    torch.manual_seed(seed)


# ============================================================
# 4. TRAINING BATCH GENERATION
# ============================================================

def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly sample consecutive character sequences.

    X: Input sequences.
    Y: Corresponding sequences shifted by one character.
    """

    if data.ndim != 1:
        raise ValueError(
            "Dataset tensor must be one-dimensional."
        )

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be positive."
        )

    if block_size <= 0 or data.numel() <= block_size:
        raise ValueError(
            "Dataset is too short for the context length."
        )

    starts = torch.randint(
        low=0,
        high=data.numel() - block_size,
        size=(batch_size,),
    )

    offsets = torch.arange(block_size)

    positions = (
        starts.unsqueeze(1)
        + offsets.unsqueeze(0)
    )

    x = data[positions]

    y = data[positions + 1]

    return x, y


# ============================================================
# 5. FIXED EVALUATION BATCH GENERATION
# ============================================================

def make_eval_batches(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate deterministic evaluation batches.

    Evaluation examples remain identical across checkpoints.

    A separate random generator is used so evaluation does
    not alter the random-number stream used for training.
    """

    if data.ndim != 1 or data.numel() <= block_size:
        raise ValueError(
            "Invalid evaluation dataset."
        )

    if batch_size <= 0 or eval_iters <= 0:
        raise ValueError(
            "Batch size and evaluation iterations must be positive."
        )

    generator = torch.Generator(device="cpu")

    generator.manual_seed(seed)

    starts = torch.randint(
        low=0,
        high=data.numel() - block_size,
        size=(eval_iters, batch_size),
        generator=generator,
    )

    offsets = torch.arange(block_size).view(1, 1, -1)

    positions = starts.unsqueeze(-1) + offsets

    x_batches = data[positions]

    y_batches = data[positions + 1]

    return x_batches, y_batches


# ============================================================
# 6. MODEL EVALUATION
# ============================================================

@torch.no_grad()
def estimate_loss(
    model: DecoderOnlyTransformer,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    evaluation_batches: dict | None = None,
) -> dict:
    """
    Calculate training and validation cross-entropy losses.

    When evaluation_batches is provided, identical examples
    are evaluated at every checkpoint.
    """

    previous_mode = model.training

    model.eval()

    if evaluation_batches is None:

        evaluation_batches = {
            "train": make_eval_batches(
                train_data,
                batch_size,
                block_size,
                eval_iters,
                seed=123,
            ),

            "validation": make_eval_batches(
                validation_data,
                batch_size,
                block_size,
                eval_iters,
                seed=456,
            ),
        }

    results = {}

    try:

        for split_name, (x_batches, y_batches) in (
            evaluation_batches.items()
        ):

            losses = []

            for batch_index in range(x_batches.size(0)):

                _, loss = model(
                    x_batches[batch_index],
                    y_batches[batch_index],
                )

                losses.append(loss.item())

            results[split_name] = (
                sum(losses) / len(losses)
            )

    finally:

        model.train(previous_mode)

    results["validation_perplexity"] = math.exp(
        min(results["validation"], 50)
    )

    return results


# ============================================================
# 7. MAIN TRAINING PIPELINE
# ============================================================

def main() -> None:

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = CONFIG.copy()

    set_seed(config["seed"])

    torch.set_num_threads(
        config["cpu_threads"]
    )

    device = torch.device("cpu")

    print("=" * 65)

    print("MINIGPT: DECODER-ONLY TRANSFORMER TRAINING")

    print("=" * 65)

    print(f"Experiment: {config['experiment_name']}")

    print(f"Device: {device}")

    print(f"PyTorch version: {torch.__version__}")

    # --------------------------------------------------------
    # 7.1 LOAD DATASET
    # --------------------------------------------------------

    train_path = DATA_DIR / "train.pt"

    validation_path = DATA_DIR / "validation.pt"

    if not train_path.is_file() or not validation_path.is_file():

        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run python -m data.prepare_data first."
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

    # --------------------------------------------------------
    # 7.2 LOAD TOKENIZER
    # --------------------------------------------------------

    tokenizer = CharacterTokenizer.load(
        DATA_DIR / "tokenizer.json"
    )

    vocab_size = tokenizer.vocab_size

    print(f"Vocabulary size: {vocab_size}")

    print(
        f"Training characters: {train_data.numel():,}"
    )

    print(
        f"Validation characters: {validation_data.numel():,}"
    )

    # --------------------------------------------------------
    # 7.3 CREATE FIXED EVALUATION SETS
    # --------------------------------------------------------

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
    # 7.4 INITIALIZE TRANSFORMER
    # --------------------------------------------------------

    model_config = {

        "vocab_size": vocab_size,

        "d_model": config["d_model"],

        "num_heads": config["num_heads"],

        "num_layers": config["num_layers"],

        "block_size": config["block_size"],

        "dropout": config["dropout"],

    }

    model = DecoderOnlyTransformer(
        **model_config
    ).to(device)

    parameter_count = model.count_parameters()

    print(f"Trainable parameters: {parameter_count:,}")

    print(f"Batch size: {config['batch_size']}")

    print(f"Context length: {config['block_size']}")

    print(f"Maximum training steps: {config['max_steps']}")

    # --------------------------------------------------------
    # 7.5 OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),

        lr=config["learning_rate"],

        weight_decay=config["weight_decay"],
    )

    records = []

    best_validation_loss = float("inf")

    best_step = 0

    # --------------------------------------------------------
    # 7.6 TRAINING LOOP
    # --------------------------------------------------------

    start_time = time.perf_counter()

    for step in range(
        1,
        config["max_steps"] + 1,
    ):

        model.train()

        x, y = get_batch(
            train_data,

            config["batch_size"],

            config["block_size"],
        )

        logits, loss = model(x, y)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        # Gradient clipping.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),

            max_norm=config["gradient_clip"],
        )

        optimizer.step()

        # ----------------------------------------------------
        # PERIODIC EVALUATION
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

            elapsed = (
                time.perf_counter() - start_time
            )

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

            # ------------------------------------------------
            # SAVE BEST CHECKPOINT
            # ------------------------------------------------

            if metrics["validation"] < best_validation_loss:

                best_validation_loss = (
                    metrics["validation"]
                )

                best_step = step

                checkpoint = {

                    "model_state_dict": model.state_dict(),

                    "model_config": model_config,

                    "training_config": config,

                    "step": step,

                    "validation_loss": best_validation_loss,

                    "parameter_count": parameter_count,

                }

                torch.save(

                    checkpoint,

                    CHECKPOINT_DIR / "baseline_1500_best.pt",

                )

    total_time = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # 7.7 SAVE EXPERIMENT METRICS
    # --------------------------------------------------------

    summary = {

        "project": "MiniGPT",

        "experiment": config["experiment_name"],

        "device": str(device),

        "model_config": model_config,

        "training_config": config,

        "evaluation_method": (
            "Fixed deterministic training and validation batches"
        ),

        "evaluation_seeds": {

            "training": config["seed"] + 1,

            "validation": config["seed"] + 2,

        },

        "parameter_count": parameter_count,

        "total_training_seconds": total_time,

        "processed_training_characters": train_data.numel(),

        "processed_validation_characters": validation_data.numel(),

        "best_checkpoint_step": best_step,

        "best_validation_loss": best_validation_loss,

        "best_validation_perplexity": math.exp(
            min(best_validation_loss, 50)
        ),

        "records": records,

    }

    metrics_path = (
        RESULTS_DIR / "baseline_1500_fixed_eval_metrics.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 7.8 LOAD BEST MODEL
    # --------------------------------------------------------

    checkpoint = torch.load(

        CHECKPOINT_DIR / "baseline_1500_best.pt",

        map_location=device,

        weights_only=True,

    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # 7.9 AUTOREGRESSIVE TEXT GENERATION
    # --------------------------------------------------------

    prompt_text = "To be, or not to be"

    missing_characters = sorted(
        set(prompt_text) - set(tokenizer.stoi)
    )

    if missing_characters:

        raise ValueError(
            "Generation prompt contains characters "
            f"missing from the training vocabulary: "
            f"{missing_characters}"
        )

    prompt = torch.tensor(

        tokenizer.encode(prompt_text),

        dtype=torch.long,

    ).unsqueeze(0)

    generated = model.generate(

        prompt,

        max_new_tokens=200,

        temperature=0.8,

        top_k=10,

    )

    generated_text = tokenizer.decode(
        generated[0].tolist()
    )

    sample_path = (
        RESULTS_DIR / "baseline_1500_fixed_eval_sample.txt"
    )

    sample_path.write_text(

        "MINIGPT BASELINE GENERATION\n"

        "Dataset: Hamlet - Folger Shakespeare Library\n"

        f"Training steps: {config['max_steps']}\n"

        f"Best checkpoint step: {best_step}\n"

        f"Validation loss: {best_validation_loss:.6f}\n"

        "\n--- GENERATION PROMPT ---\n\n"

        + prompt_text

        + "\n\n--- GENERATED TEXT ---\n\n"

        + generated_text,

        encoding="utf-8",

    )

    # --------------------------------------------------------
    # 7.10 FINAL REPORT
    # --------------------------------------------------------

    print("=" * 65)

    print("TRAINING COMPLETED")

    print("=" * 65)

    print(f"Total training time: {total_time:.2f} seconds")

    print(f"Best checkpoint step: {best_step}")

    print(
        f"Best validation loss: {best_validation_loss:.4f}"
    )

    print(

        "Best validation perplexity: "

        f"{math.exp(min(best_validation_loss, 50)):.2f}"

    )

    print(f"Trainable parameters: {parameter_count:,}")

    print(f"Metrics saved: {metrics_path}")

    print(f"Generated sample saved: {sample_path}")

    print(
        "Checkpoint saved: checkpoints/baseline_1500_best.pt"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()
