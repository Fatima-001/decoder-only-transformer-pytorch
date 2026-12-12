
"""Run additional random-seed replications of MiniGPT architecture experiments."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import torch

import training.run_experiments as runner
from models.tokenizer import CharacterTokenizer


EXISTING_SEED = 42
ADDITIONAL_SEEDS = (123, 2026)
ALL_SEEDS = (EXISTING_SEED,) + ADDITIONAL_SEEDS

ROOT = runner.ROOT
DATA_DIR = runner.DATA_DIR

RESULTS_BASE = (
    ROOT / "experiments" / "results" / "architecture_replicates"
)

CHECKPOINT_BASE = (
    ROOT / "checkpoints" / "architecture_replicates"
)

COMPARISON_FIELDS = (
    "experiment",
    "embedding_dimension",
    "attention_heads",
    "transformer_layers",
    "parameters",
    "training_seconds",
    "validation_loss",
    "perplexity",
    "throughput_chars_per_second",
    "best_checkpoint_step",
)


def load_comparison(path: Path, expected_names: set[str]) -> list[dict]:
    """Load and validate one seed's architecture comparison."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing comparison file: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        rows = json.load(file)

    if not isinstance(rows, list):
        raise ValueError(
            f"Expected a JSON list in {path}"
        )

    names = {
        row.get("experiment")
        for row in rows
    }

    if len(rows) != len(expected_names) or names != expected_names:
        raise ValueError(
            f"Unexpected experiment rows in {path}. "
            f"Expected {sorted(expected_names)}, "
            f"received {sorted(names)}."
        )

    for row in rows:
        missing = [
            field for field in COMPARISON_FIELDS
            if field not in row
        ]

        if missing:
            raise ValueError(
                f"Missing fields in {path} "
                f"for {row.get('experiment')}: {missing}"
            )

    return rows


def load_dataset_and_tokenizer():
    """Load the existing prepared dataset and tokenizer."""

    train_path = DATA_DIR / "train.pt"
    validation_path = DATA_DIR / "validation.pt"
    tokenizer_path = DATA_DIR / "tokenizer.json"

    for path in (
        train_path,
        validation_path,
        tokenizer_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required prepared-data file not found: {path}"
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


def prepare_batches(
    config: dict,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
):
    """Generate shared training and evaluation batches for one seed."""

    training_batches = runner.make_training_batches(
        data=train_data,
        batch_size=config["batch_size"],
        block_size=config["block_size"],
        steps=config["max_steps"],
        seed=config["seed"] + 100,
    )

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

    return training_batches, evaluation_batches


def run_one_seed(
    seed: int,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    tokenizer: CharacterTokenizer,
    expected_names: set[str],
) -> list[dict]:
    """Run all configurations for one seed."""

    results_dir = RESULTS_BASE / f"seed_{seed}"
    checkpoint_dir = CHECKPOINT_BASE / f"seed_{seed}"

    comparison_path = (
        results_dir / "architecture_comparison.json"
    )

    # Reuse a previous run only if its comparison is complete.
    if comparison_path.is_file():
        try:
            existing_rows = load_comparison(
                comparison_path,
                expected_names,
            )

            print(
                f"\nSeed {seed}: complete results found. "
                "Reusing existing results."
            )

            return existing_rows

        except (ValueError, json.JSONDecodeError) as error:
            print(
                f"\nSeed {seed}: existing comparison is incomplete "
                f"or invalid. Re-running this seed. Details: {error}"
            )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = runner.BASE_CONFIG.copy()
    config["seed"] = seed

    torch.set_num_threads(
        config["cpu_threads"]
    )

    training_batches, evaluation_batches = prepare_batches(
        config,
        train_data,
        validation_data,
    )

    # Direct new results and checkpoints into this seed's folders.
    runner.RESULTS_DIR = results_dir
    runner.CHECKPOINT_DIR = checkpoint_dir

    seed_results = []

    started = time.perf_counter()

    print("\n" + "=" * 68)
    print(f"ARCHITECTURE SCREENING — SEED {seed}")
    print("=" * 68)

    for index, experiment in enumerate(
        runner.EXPERIMENTS,
        start=1,
    ):
        print(
            f"\nSeed {seed}: experiment "
            f"{index}/{len(runner.EXPERIMENTS)} "
            f"— {experiment['name']}"
        )

        result = runner.run_experiment(
            experiment=experiment,
            base_config=config,
            train_data=train_data,
            validation_data=validation_data,
            tokenizer=tokenizer,
            training_batches=training_batches,
            evaluation_batches=evaluation_batches,
        )

        seed_results.append(result)

    elapsed = time.perf_counter() - started

    # Save the normal comparison files for this seed.
    runner.save_comparison(seed_results)

    print(
        f"\nSeed {seed} completed in {elapsed:.2f} seconds."
    )

    print("Results:", results_dir)
    print("Checkpoints:", checkpoint_dir)

    return load_comparison(
        comparison_path,
        expected_names,
    )


def build_aggregate(
    seed_rows: dict[int, list[dict]],
) -> tuple[list[dict], list[dict]]:
    """Combine all runs and calculate mean and sample standard deviation."""

    runs = []

    rows_by_experiment = {}

    for seed in ALL_SEEDS:
        for row in seed_rows[seed]:
            runs.append({
                "seed": seed,
                **row,
            })

            rows_by_experiment.setdefault(
                row["experiment"],
                {},
            )[seed] = row

    summaries = []

    for experiment in runner.EXPERIMENTS:

        name = experiment["name"]

        by_seed = rows_by_experiment.get(
            name,
            {},
        )

        if set(by_seed) != set(ALL_SEEDS):
            raise ValueError(
                f"Missing results for {name}: "
                f"{sorted(by_seed)}"
            )

        validation_losses = [
            by_seed[s]["validation_loss"]
            for s in ALL_SEEDS
        ]

        perplexities = [
            by_seed[s]["perplexity"]
            for s in ALL_SEEDS
        ]

        training_times = [
            by_seed[s]["training_seconds"]
            for s in ALL_SEEDS
        ]

        throughputs = [
            by_seed[s]["throughput_chars_per_second"]
            for s in ALL_SEEDS
        ]

        parameter_counts = {
            by_seed[s]["parameters"]
            for s in ALL_SEEDS
        }

        if len(parameter_counts) != 1:
            raise ValueError(
                f"Parameter count changed across seeds for {name}."
            )

        summaries.append({

            "experiment": name,

            "embedding_dimension": experiment["d_model"],

            "attention_heads": experiment["num_heads"],

            "transformer_layers": experiment["num_layers"],

            "parameters": parameter_counts.pop(),

            "mean_validation_loss": statistics.mean(
                validation_losses
            ),

            "std_validation_loss": statistics.stdev(
                validation_losses
            ),

            "mean_perplexity": statistics.mean(
                perplexities
            ),

            "std_perplexity": statistics.stdev(
                perplexities
            ),

            "mean_training_seconds": statistics.mean(
                training_times
            ),

            "std_training_seconds": statistics.stdev(
                training_times
            ),

            "mean_throughput_chars_per_second": statistics.mean(
                throughputs
            ),

            "validation_loss_seed_42": by_seed[42]["validation_loss"],

            "validation_loss_seed_123": by_seed[123]["validation_loss"],

            "validation_loss_seed_2026": by_seed[2026]["validation_loss"],

            "perplexity_seed_42": by_seed[42]["perplexity"],

            "perplexity_seed_123": by_seed[123]["perplexity"],

            "perplexity_seed_2026": by_seed[2026]["perplexity"],

        })

    summaries.sort(
        key=lambda row: row["mean_validation_loss"]
    )

    return runs, summaries


def save_aggregate(
    runs: list[dict],
    summaries: list[dict],
) -> None:
    """Save the combined three-seed comparison."""

    RESULTS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        RESULTS_BASE / "multi_seed_comparison.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summaries[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summaries)

    json_path = (
        RESULTS_BASE / "multi_seed_comparison.json"
    )

    payload = {

        "seeds": list(ALL_SEEDS),

        "number_of_configurations": len(runner.EXPERIMENTS),

        "number_of_runs": len(runs),

        "methodology": (
            "Seven architecture configurations were evaluated "
            "with three random seeds (42, 123, 2026). "
            "Within each seed, all configurations used the same "
            "pre-generated training batches and fixed evaluation "
            "batches. Summary standard deviations are sample "
            "standard deviations. Seed 42 was read from the "
            "existing screening results and was not rerun."
        ),

        "runs": runs,

        "summary_sorted_by_mean_validation_loss": summaries,

    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
        )

    print("\n" + "=" * 92)
    print("THREE-SEED ARCHITECTURE COMPARISON")
    print("=" * 92)

    print(
        f"{'Experiment':<23}"
        f"{'Params':>11}"
        f"{'Mean val loss':>16}"
        f"{'SD':>10}"
        f"{'Mean ppl':>12}"
        f"{'Mean sec':>12}"
    )

    print("-" * 84)

    for row in summaries:
        print(
            f"{row['experiment']:<23}"
            f"{row['parameters']:>11,}"
            f"{row['mean_validation_loss']:>16.4f}"
            f"{row['std_validation_loss']:>10.4f}"
            f"{row['mean_perplexity']:>12.2f}"
            f"{row['mean_training_seconds']:>12.2f}"
        )

    print("\nCSV:", csv_path)
    print("JSON:", json_path)


def main() -> None:

    print("=" * 68)
    print("MINIGPT MULTI-SEED ARCHITECTURE REPLICATIONS")
    print("=" * 68)

    print("Project:", ROOT)
    print("Seeds:", ALL_SEEDS)
    print("Configurations:", len(runner.EXPERIMENTS))

    runner.validate_experiments()

    expected_names = {
        experiment["name"]
        for experiment in runner.EXPERIMENTS
    }

    if len(expected_names) != len(runner.EXPERIMENTS):
        raise ValueError(
            "Experiment names must be unique."
        )

    # Load and validate the original seed-42 results.
    original_comparison = (
        ROOT
        / "experiments"
        / "results"
        / "architecture_screening"
        / "architecture_comparison.json"
    )

    seed_rows = {
        EXISTING_SEED: load_comparison(
            original_comparison,
            expected_names,
        )
    }

    # Load our prepared data.
    train_data, validation_data, tokenizer = (
        load_dataset_and_tokenizer()
    )

    print("\nVocabulary:", tokenizer.vocab_size)

    print(
        "Training characters:",
        f"{train_data.numel():,}",
    )

    print(
        "Validation characters:",
        f"{validation_data.numel():,}",
    )

    original_results_dir = runner.RESULTS_DIR
    original_checkpoint_dir = runner.CHECKPOINT_DIR

    try:

        for seed in ADDITIONAL_SEEDS:

            seed_rows[seed] = run_one_seed(
                seed=seed,
                train_data=train_data,
                validation_data=validation_data,
                tokenizer=tokenizer,
                expected_names=expected_names,
            )

    finally:

        # Restore the original experiment paths.
        runner.RESULTS_DIR = original_results_dir
        runner.CHECKPOINT_DIR = original_checkpoint_dir

    runs, summaries = build_aggregate(
        seed_rows
    )

    save_aggregate(
        runs,
        summaries,
    )

    print("\n" + "=" * 68)
    print("ALL REPLICATIONS COMPLETED")
    print("=" * 68)

    print(
        "Completed runs:",
        len(runs),
    )

    print(
        "Seeds:",
        len(ALL_SEEDS),
    )

    print(
        "Configurations:",
        len(runner.EXPERIMENTS),
    )


if __name__ == "__main__":
    main()
