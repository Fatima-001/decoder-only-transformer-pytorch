
"""Train MiniGPT using byte-level BPE on WikiText-2."""

import json
import time
from pathlib import Path

import torch

import training.run_experiments as runner

from models.bpe_tokenizer import ByteLevelBPETokenizer
from models.transformer import DecoderOnlyTransformer


ROOT = runner.ROOT

SOURCE_DIR = ROOT / "data" / "wikitext2" / "processed"

BPE_DIR = ROOT / "data" / "wikitext2_bpe" / "processed"

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "wikitext2_bpe_5000"
)

RESULTS_DIR = (
    ROOT / "experiments" / "results" / "wikitext2_bpe_5000"
)

VOCAB_SIZE = 2048
MIN_FREQUENCY = 2

SEED = 42
TRAINING_STEPS = 5000
EVALUATION_INTERVAL = 500


def prepare_bpe_data():
    """Train tokenizer on train text and encode official splits."""

    print("\n" + "=" * 68)
    print("BPE TOKENIZER TRAINING AND DATA PREPARATION")
    print("=" * 68)

    train_text_path = SOURCE_DIR / "train.txt"

    required_text_files = [
        SOURCE_DIR / "train.txt",
        SOURCE_DIR / "validation.txt",
        SOURCE_DIR / "test.txt",
    ]

    for path in required_text_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    BPE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer_path = BPE_DIR / "tokenizer.json"

    # Reuse an existing tokenizer if an earlier preparation
    # attempt already completed.
    if tokenizer_path.is_file():

        print("\nLoading previously trained BPE tokenizer...")

        tokenizer = ByteLevelBPETokenizer.load(
            tokenizer_path
        )

        if tokenizer.vocab_size != VOCAB_SIZE:
            raise ValueError(
                f"Existing BPE vocabulary has "
                f"{tokenizer.vocab_size} tokens; "
                f"expected {VOCAB_SIZE}."
            )

    else:

        tokenizer = ByteLevelBPETokenizer.train_from_file(
            train_file=train_text_path,
            vocab_size=VOCAB_SIZE,
            min_frequency=MIN_FREQUENCY,
        )

        tokenizer.save(tokenizer_path)

    print("\nTokenizer vocabulary:", tokenizer.vocab_size)

    # Verify lossless encoding and decoding.
    verification_text = (
        "Hello, Transformer! Café — 2026.\n"
        "A new sentence with punctuation."
    )

    verification_ids = tokenizer.encode(
        verification_text
    )

    reconstructed = tokenizer.decode(
        verification_ids
    )

    if reconstructed != verification_text:
        raise ValueError(
            "BPE tokenizer failed its encode/decode round-trip test."
        )

    if tokenizer.unk_token_id in verification_ids:
        raise ValueError(
            "Unexpected unknown token in byte-level verification."
        )

    print("Tokenizer round-trip test passed.")

    split_statistics = {}

    # Encode the three official splits separately.
    for split_name in (
        "train",
        "validation",
        "test",
    ):

        text_path = SOURCE_DIR / f"{split_name}.txt"

        text = text_path.read_text(
            encoding="utf-8"
        )

        token_ids = tokenizer.encode(text)

        unknown_count = token_ids.count(
            tokenizer.unk_token_id
        )

        if unknown_count:
            raise ValueError(
                f"Unexpected unknown tokens in {split_name}: "
                f"{unknown_count}"
            )

        tensor = torch.tensor(
            token_ids,
            dtype=torch.long,
        )

        tensor_path = BPE_DIR / f"{split_name}.pt"

        torch.save(
            tensor,
            tensor_path,
        )

        compression_ratio = (
            len(text) / len(token_ids)
            if token_ids else 0.0
        )

        split_statistics[split_name] = {

            "characters": len(text),

            "tokens": len(token_ids),

            "unknown_tokens": unknown_count,

            "characters_per_token": compression_ratio,

        }

        print(f"\n{split_name.capitalize()} split")

        print("Characters:", f"{len(text):,}")

        print("BPE tokens:", f"{len(token_ids):,}")

        print(
            "Characters per token:",
            f"{compression_ratio:.2f}",
        )

        print("Unknown tokens:", unknown_count)

    # Preserve the source dataset provenance.
    source_metadata_path = SOURCE_DIR / "metadata.json"

    source_metadata = {}

    if source_metadata_path.is_file():
        source_metadata = json.loads(
            source_metadata_path.read_text(
                encoding="utf-8"
            )
        )

    metadata = {

        "dataset": "WikiText-2 raw",

        "source_metadata": source_metadata,

        "tokenization": "Byte-level Byte Pair Encoding",

        "vocabulary_size": tokenizer.vocab_size,

        "target_vocabulary_size": VOCAB_SIZE,

        "minimum_pair_frequency": MIN_FREQUENCY,

        "tokenizer_training_data": "Official training split only",

        "unknown_token_id": tokenizer.unk_token_id,

        "round_trip_test": "Passed",

        "statistics": split_statistics,

    }

    metadata_path = BPE_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nBPE data preparation completed.")

    print("Tokenizer:", tokenizer_path)

    print("Metadata:", metadata_path)

    return tokenizer


def load_training_tensors():

    train_data = torch.load(
        BPE_DIR / "train.pt",
        map_location="cpu",
        weights_only=True,
    )

    validation_data = torch.load(
        BPE_DIR / "validation.pt",
        map_location="cpu",
        weights_only=True,
    )

    return train_data, validation_data


def generate_samples(checkpoint_path, tokenizer):
    """Generate representative WikiText-style continuations."""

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
        " Researchers have discovered that",
        " The government announced that",
    ]

    results = []

    for index, prompt_text in enumerate(prompts):

        prompt_ids = tokenizer.encode(
            prompt_text
        )

        if tokenizer.unk_token_id in prompt_ids:
            raise ValueError(
                f"Unknown token in prompt: {prompt_text}"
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
                    max_new_tokens=120,
                    temperature=0.8,
                    top_k=10,
                )

        generated_ids = generated[0].tolist()

        results.append({

            "prompt": prompt_text,

            "generated_text": tokenizer.decode(
                generated_ids
            ),

            "continuation": tokenizer.decode(
                generated_ids[len(prompt_ids):]
            ),

            "temperature": 0.8,

            "top_k": 10,

        })

    return results


def main():

    print("=" * 68)
    print("MINIGPT BYTE-LEVEL BPE TRANSFORMER")
    print("=" * 68)

    experiment_source = next(
        (
            experiment
            for experiment in runner.EXPERIMENTS
            if experiment["name"] == "B2_large_embedding"
        ),
        None,
    )

    if experiment_source is None:
        raise ValueError("B2 architecture was not found.")

    experiment = experiment_source.copy()

    experiment["name"] = "wikitext2_byte_bpe_B2"

    experiment["description"] = (
        "B2 decoder-only Transformer with byte-level BPE "
        "tokenization trained on WikiText-2."
    )

    checkpoint_path = (
        CHECKPOINT_DIR / "wikitext2_byte_bpe_B2_best.pt"
    )

    metrics_path = (
        RESULTS_DIR / "wikitext2_byte_bpe_B2_metrics.json"
    )

    # Never overwrite a completed training run.
    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "BPE training output already exists. "
            "Preserve or inspect it before running again."
        )

    # --------------------------------------------------------
    # Prepare tokenizer and tokenized dataset
    # --------------------------------------------------------

    tokenizer = prepare_bpe_data()

    train_data, validation_data = load_training_tensors()

    print("\nTraining dataset loaded.")

    print("Vocabulary:", tokenizer.vocab_size)

    print("Training tokens:", f"{train_data.numel():,}")

    print("Validation tokens:", f"{validation_data.numel():,}")

    print("Official test split will not be used for training.")

    # --------------------------------------------------------
    # Training configuration
    # --------------------------------------------------------

    config = runner.BASE_CONFIG.copy()

    config.update({

        "seed": SEED,

        "max_steps": TRAINING_STEPS,

        "eval_interval": EVALUATION_INTERVAL,

        "block_size": 96,

        "generation_tokens": 120,

        "generation_temperature": 0.8,

        "generation_top_k": 10,

    })

    torch.set_num_threads(
        config["cpu_threads"]
    )

    print("\nModel configuration:")

    print("Embedding dimension:", experiment["d_model"])

    print("Attention heads:", experiment["num_heads"])

    print("Transformer layers:", experiment["num_layers"])

    print("Vocabulary:", tokenizer.vocab_size)

    print("Context length:", config["block_size"], "tokens")

    print("Training steps:", TRAINING_STEPS)

    # --------------------------------------------------------
    # Reproducible training batches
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
    # Train with isolated checkpoints and results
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

    # --------------------------------------------------------
    # Generate examples using the BPE model
    # --------------------------------------------------------

    print("\nGenerating English prose continuations...")

    samples = generate_samples(
        checkpoint_path,
        tokenizer,
    )

    samples_path = RESULTS_DIR / "generation_samples.json"

    samples_path.write_text(
        json.dumps(
            samples,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Final metadata
    # --------------------------------------------------------

    metadata = {

        "project": "MiniGPT Studio",

        "experiment": "WikiText-2 Byte-Level BPE B2",

        "dataset": "WikiText-2 raw",

        "tokenizer": "Byte-level BPE",

        "vocabulary_size": tokenizer.vocab_size,

        "training_steps": TRAINING_STEPS,

        "seed": SEED,

        "model_config": result["model_config"],

        "parameter_count": result["parameter_count"],

        "training_config": result["training_config"],

        "best_checkpoint_step": result["best_checkpoint_step"],

        "best_validation_loss": result["best_validation_loss"],

        "best_validation_perplexity": (
            result["best_validation_perplexity"]
        ),

        "training_seconds": result["total_training_seconds"],

        "script_elapsed_seconds": elapsed,

        "checkpoint": str(checkpoint_path),

        "tokenizer_path": str(
            BPE_DIR / "tokenizer.json"
        ),

        "generation_samples": str(samples_path),

        "test_split_used_for_training": False,

    }

    metadata_path = RESULTS_DIR / "bpe_model_metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("BYTE-LEVEL BPE MODEL TRAINING COMPLETED")
    print("=" * 68)

    print("Vocabulary:", tokenizer.vocab_size)

    print("Parameters:", f"{result['parameter_count']:,}")

    print("Best step:", result["best_checkpoint_step"])

    print(
        "Validation loss:",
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

    print("Generated samples:", samples_path)

    print("Metadata:", metadata_path)

    print("=" * 68)


if __name__ == "__main__":
    main()
