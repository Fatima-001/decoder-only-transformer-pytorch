
"""Train the B2 Transformer on WikiText-2 for 5,000 steps."""

import json
import time
from pathlib import Path

import torch

import training.run_experiments as runner

from models.tokenizer import CharacterTokenizer


ROOT = runner.ROOT

DATA_DIR = ROOT / "data" / "wikitext2" / "processed"

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "wikitext2_extended_5000"
)

RESULTS_DIR = (
    ROOT / "experiments" / "results" / "wikitext2_extended_5000"
)

SEED = 42
TRAINING_STEPS = 5000
EVALUATION_INTERVAL = 500


def load_dataset():
    """Load WikiText-2 training and validation data."""

    required_files = [
        DATA_DIR / "train.pt",
        DATA_DIR / "validation.pt",
        DATA_DIR / "tokenizer.json",
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    train_data = torch.load(
        DATA_DIR / "train.pt",
        map_location="cpu",
        weights_only=True,
    )

    validation_data = torch.load(
        DATA_DIR / "validation.pt",
        map_location="cpu",
        weights_only=True,
    )

    tokenizer = CharacterTokenizer.load(
        DATA_DIR / "tokenizer.json"
    )

    return train_data, validation_data, tokenizer


def generate_samples(checkpoint_path, tokenizer):
    """Generate continuations using the trained WikiText-2 model."""

    import json

    from models.transformer import DecoderOnlyTransformer

    checkpoint = torch.load(
        checkpoint_path,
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

    prompts = [
        " The history of the United States",
        " In the early twentieth century",
        " The development of science and technology",
        " The government announced that",
        " Researchers have discovered that",
    ]

    results = []

    for index, prompt_text in enumerate(prompts):

        prompt_ids = tokenizer.encode(prompt_text)

        if 0 in prompt_ids:
            raise ValueError(
                f"Unknown characters in generation prompt: {prompt_text}"
            )

        if len(prompt_ids) > model.block_size:
            raise ValueError(
                f"Prompt exceeds context length: {prompt_text}"
            )

        input_ids = torch.tensor(
            prompt_ids,
            dtype=torch.long,
        ).unsqueeze(0)

        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(SEED + index)

            with torch.inference_mode():

                generated = model.generate(
                    input_ids,
                    max_new_tokens=150,
                    temperature=0.8,
                    top_k=10,
                )

        generated_text = tokenizer.decode(
            generated[0].tolist()
        )

        results.append({
            "prompt": prompt_text,
            "generated_text": generated_text,
            "temperature": 0.8,
            "top_k": 10,
        })

    return results


def main():

    print("=" * 68)
    print("WIKITEXT-2 B2 EXTENDED TRAINING")
    print("=" * 68)

    experiment_source = next(
        (
            item
            for item in runner.EXPERIMENTS
            if item["name"] == "B2_large_embedding"
        ),
        None,
    )

    if experiment_source is None:
        raise ValueError("B2 architecture was not found.")

    experiment = experiment_source.copy()

    experiment["name"] = "wikitext2_B2_extended_5000"

    experiment["description"] = (
        "B2 Transformer trained on WikiText-2 for 5,000 steps."
    )

    checkpoint_path = (
        CHECKPOINT_DIR / "wikitext2_B2_extended_5000_best.pt"
    )

    metrics_path = (
        RESULTS_DIR / "wikitext2_B2_extended_5000_metrics.json"
    )

    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "Extended training results already exist. "
            "Preserve them before attempting another run."
        )

    config = runner.BASE_CONFIG.copy()

    config.update({
        "seed": SEED,
        "max_steps": TRAINING_STEPS,
        "eval_interval": EVALUATION_INTERVAL,
    })

    torch.set_num_threads(
        config["cpu_threads"]
    )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nLoading WikiText-2...")

    train_data, validation_data, tokenizer = load_dataset()

    print("Vocabulary:", tokenizer.vocab_size)

    print(
        "Training characters:",
        f"{train_data.numel():,}",
    )

    print(
        "Validation characters:",
        f"{validation_data.numel():,}",
    )

    print("Test split will remain untouched.")

    # --------------------------------------------------------
    # Prepare reproducible training batches
    # --------------------------------------------------------

    print("\nPreparing training batches...")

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

    # --------------------------------------------------------
    # Configure separate output locations
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_checkpoint_dir = runner.CHECKPOINT_DIR
    original_results_dir = runner.RESULTS_DIR

    started = time.perf_counter()

    try:

        runner.CHECKPOINT_DIR = CHECKPOINT_DIR
        runner.RESULTS_DIR = RESULTS_DIR

        print("\nArchitecture:")
        print("Embedding dimension:", experiment["d_model"])
        print("Attention heads:", experiment["num_heads"])
        print("Transformer layers:", experiment["num_layers"])
        print("Context length:", config["block_size"])
        print("Training steps:", TRAINING_STEPS)
        print("Random seed:", SEED)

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

    elapsed = time.perf_counter() - started

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    saved_checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if saved_checkpoint["model_config"] != result["model_config"]:
        raise ValueError("Checkpoint configuration mismatch.")

    # --------------------------------------------------------
    # Generate examples
    # --------------------------------------------------------

    print("\nGenerating modern-English text continuations...")

    generated_samples = generate_samples(
        checkpoint_path,
        tokenizer,
    )

    samples_path = (
        RESULTS_DIR / "generation_samples.json"
    )

    with samples_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            generated_samples,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {

        "model": "MiniGPT B2",

        "dataset": "WikiText-2 raw",

        "training_steps": TRAINING_STEPS,

        "seed": SEED,

        "model_config": result["model_config"],

        "training_config": result["training_config"],

        "parameter_count": result["parameter_count"],

        "best_checkpoint_step": result["best_checkpoint_step"],

        "best_validation_loss": result["best_validation_loss"],

        "best_validation_perplexity": (
            result["best_validation_perplexity"]
        ),

        "training_seconds": result["total_training_seconds"],

        "script_elapsed_seconds": elapsed,

        "checkpoint": str(checkpoint_path),

        "generation_samples": str(samples_path),

        "test_split_used": False,

    }

    metadata_path = (
        RESULTS_DIR / "extended_model_metadata.json"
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

    print("\n" + "=" * 68)
    print("WIKITEXT-2 EXTENDED TRAINING COMPLETED")
    print("=" * 68)

    print("Parameters:", f"{result['parameter_count']:,}")

    print("Best step:", result["best_checkpoint_step"])

    print(
        "Best validation loss:",
        f"{result['best_validation_loss']:.4f}",
    )

    print(
        "Perplexity:",
        f"{result['best_validation_perplexity']:.2f}",
    )

    print(
        "Training time:",
        f"{result['total_training_seconds']:.2f} seconds",
    )

    print("\nCheckpoint:", checkpoint_path)
    print("Metrics:", metrics_path)
    print("Samples:", samples_path)
    print("Metadata:", metadata_path)

    print("=" * 68)


if __name__ == "__main__":
    main()
