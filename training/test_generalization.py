
"""Test whether MiniGPT generalizes beyond its Hamlet training data.

This is an exploratory modern-English evaluation, not a standardized benchmark.
The existing checkpoint and training data are never modified.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from models.transformer import DecoderOnlyTransformer
from models.tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "extended_model_5000"
    / "B2_large_embedding_best.pt"
)

TOKENIZER_PATH = (
    ROOT / "data" / "processed" / "tokenizer.json"
)

RESULTS_DIR = (
    ROOT / "experiments" / "results" / "extended_model_5000"
)

OUTPUT_PATH = RESULTS_DIR / "generalization_evaluation.txt"
METRICS_PATH = RESULTS_DIR / "generalization_metrics.json"

GENERATION_TEMPERATURE = 0.6
GENERATION_TOP_K = 10
GENERATION_TOKENS = 100
GENERATION_SEED = 1234


# Original modern-English text written for this evaluation.
# These passages are not taken from Hamlet.

EVALUATION_TEXTS = [
    (
        "Every morning, students walk to school and talk "
        "about the lessons they will study."
    ),
    (
        "A computer program receives information, processes "
        "the input, and produces an output."
    ),
    (
        "Water changes into vapor when it is heated, then "
        "it can form clouds in the sky."
    ),
    (
        "Learning a new subject takes time, patience, practice, "
        "and a willingness to ask questions."
    ),
    (
        "The library is quiet, and people read books or use "
        "computers to complete their work."
    ),
    (
        "A small team designed a machine that can sort objects "
        "by their shape and color."
    ),
    (
        "Good communication helps people share ideas, solve "
        "problems, and understand one another."
    ),
    (
        "The train arrived at the station while passengers "
        "waited beside the platform."
    ),
]


# New prompts from different subject areas.

GENERATION_PROMPTS = [
    "Machine learning helps computers find patterns in information.",
    "Hello, how are you today? I hope your day is going well.",
    "An algorithm is a sequence of steps used to solve a problem.",
    "Climate change affects weather, oceans, forests, and cities.",
    "Students use computers to learn new skills and explore ideas.",
]


def load_model():
    """Load the trained checkpoint and matching tokenizer."""

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(TOKENIZER_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)

    model = DecoderOnlyTransformer(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError(
            "Tokenizer and model vocabulary sizes do not match."
        )

    return model, tokenizer, checkpoint


def encode_and_check(text, tokenizer):
    """Encode text and identify characters outside the vocabulary."""

    token_ids = tokenizer.encode(text)

    unknown_chars = [
        character
        for character, token_id in zip(text, token_ids)
        if token_id == 0
    ]

    if len(token_ids) != len(text):
        raise ValueError(
            "Character tokenizer returned an unexpected number "
            "of token IDs."
        )

    if unknown_chars:
        unique_unknowns = sorted(set(unknown_chars))

        raise ValueError(
            "Evaluation text contains unknown characters: "
            + ", ".join(repr(char) for char in unique_unknowns)
            + ". Replace these characters with ones supported "
            "by the training vocabulary before evaluation."
        )

    return token_ids


def evaluate_next_character_prediction(
    model,
    tokenizer,
    passages,
):
    """Calculate cross-entropy and perplexity on modern-English passages."""

    total_loss = 0.0
    total_predictions = 0
    passage_results = []

    for index, passage in enumerate(passages, start=1):

        token_ids = encode_and_check(
            passage,
            tokenizer,
        )

        if len(token_ids) < 2:
            raise ValueError(
                f"Passage {index} is too short."
            )

        if len(token_ids) - 1 > model.block_size:
            raise ValueError(
                f"Passage {index} exceeds the model's "
                f"{model.block_size}-character context length."
            )

        # Each character is predicted from the preceding characters.
        x = torch.tensor(
            token_ids[:-1],
            dtype=torch.long,
        ).unsqueeze(0)

        y = torch.tensor(
            token_ids[1:],
            dtype=torch.long,
        ).unsqueeze(0)

        with torch.inference_mode():

            logits, _ = model(x, y)

            passage_loss_sum = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                y.reshape(-1),
                reduction="sum",
            ).item()

        prediction_count = y.numel()

        passage_mean_loss = (
            passage_loss_sum / prediction_count
        )

        total_loss += passage_loss_sum
        total_predictions += prediction_count

        passage_results.append({

            "passage_number": index,

            "input_characters": len(passage),

            "predicted_characters": prediction_count,

            "mean_cross_entropy": passage_mean_loss,

            "text": passage,

        })

    overall_loss = total_loss / total_predictions
    perplexity = math.exp(overall_loss)

    return {

        "evaluation_type": (
            "Exploratory out-of-domain next-character prediction"
        ),

        "dataset_description": (
            "Eight original, manually written modern-English passages. "
            "They are separate from the Hamlet training and validation "
            "files. This is not a standardized benchmark."
        ),

        "passage_count": len(passages),

        "predicted_characters": total_predictions,

        "unknown_characters": 0,

        "mean_cross_entropy": overall_loss,

        "perplexity": perplexity,

        "passages": passage_results,

    }


def generate_continuations(
    model,
    tokenizer,
    prompts,
):
    """Generate continuations for unfamiliar prompts."""

    generated_results = []

    for index, prompt_text in enumerate(prompts, start=1):

        prompt_ids = encode_and_check(
            prompt_text,
            tokenizer,
        )

        if len(prompt_ids) > model.block_size:
            raise ValueError(
                f"Generation prompt {index} exceeds the context length."
            )

        input_ids = torch.tensor(
            prompt_ids,
            dtype=torch.long,
        ).unsqueeze(0)

        # Use the same seed for reproducible comparisons.
        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(GENERATION_SEED)

            with torch.inference_mode():

                generated_ids = model.generate(
                    input_ids,
                    max_new_tokens=GENERATION_TOKENS,
                    temperature=GENERATION_TEMPERATURE,
                    top_k=GENERATION_TOP_K,
                )

        generated_text = tokenizer.decode(
            generated_ids[0].tolist()
        )

        continuation = tokenizer.decode(
            generated_ids[0].tolist()[len(prompt_ids):]
        )

        generated_results.append({

            "prompt": prompt_text,

            "generated_text": generated_text,

            "continuation": continuation,

            "temperature": GENERATION_TEMPERATURE,

            "top_k": GENERATION_TOP_K,

            "generation_seed": GENERATION_SEED,

        })

    return generated_results


def main():

    torch.set_num_threads(2)

    print("=" * 68)
    print("MINIGPT OUT-OF-DOMAIN GENERALIZATION EVALUATION")
    print("=" * 68)

    print("\nLoading 5,000-step B2 checkpoint...")

    model, tokenizer, checkpoint = load_model()

    print("Model loaded successfully.")

    print("Training step:", checkpoint["step"])

    print("Validation loss:", checkpoint["validation_loss"])

    print("Parameters:", checkpoint["parameter_count"])

    print("Vocabulary:", tokenizer.vocab_size)

    print("Context length:", model.block_size)

    # --------------------------------------------------------
    # Test next-character prediction
    # --------------------------------------------------------

    print("\n" + "-" * 68)
    print("TEST 1: MODERN-ENGLISH NEXT-CHARACTER PREDICTION")
    print("-" * 68)

    prediction_results = evaluate_next_character_prediction(
        model,
        tokenizer,
        EVALUATION_TEXTS,
    )

    print(
        "Passages evaluated:",
        prediction_results["passage_count"],
    )

    print(
        "Characters predicted:",
        prediction_results["predicted_characters"],
    )

    print(
        "Unknown characters:",
        prediction_results["unknown_characters"],
    )

    print(
        "Mean cross-entropy:",
        f"{prediction_results['mean_cross_entropy']:.4f}",
    )

    print(
        "Perplexity:",
        f"{prediction_results['perplexity']:.4f}",
    )

    for passage in prediction_results["passages"]:

        print(
            f"\nPassage {passage['passage_number']} "
            f"| Loss: {passage['mean_cross_entropy']:.4f}"
        )

        print(passage["text"])

    # --------------------------------------------------------
    # Test text generation from new prompts
    # --------------------------------------------------------

    print("\n" + "-" * 68)
    print("TEST 2: GENERATION FROM UNFAMILIAR PROMPTS")
    print("-" * 68)

    generation_results = generate_continuations(
        model,
        tokenizer,
        GENERATION_PROMPTS,
    )

    for index, item in enumerate(
        generation_results,
        start=1,
    ):

        print(f"\nPrompt {index}:")
        print(item["prompt"])

        print("\nGenerated text:")
        print(item["generated_text"])

    # --------------------------------------------------------
    # Save results without modifying the checkpoint
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {

        "model": "MiniGPT B2",

        "checkpoint": str(CHECKPOINT_PATH),

        "checkpoint_step": checkpoint["step"],

        "checkpoint_validation_loss": (
            checkpoint["validation_loss"]
        ),

        "model_config": checkpoint["model_config"],

        "generation_settings": {
            "temperature": GENERATION_TEMPERATURE,
            "top_k": GENERATION_TOP_K,
            "max_new_tokens": GENERATION_TOKENS,
            "seed": GENERATION_SEED,
        },

        "next_character_evaluation": prediction_results,

        "generation_evaluation": generation_results,

        "limitations": [
            "This evaluation uses a small manually written corpus.",
            "It is not a standardized language-model benchmark.",
            "The model was trained on Hamlet, not general-purpose text.",
            "Text generation does not test factual question answering.",
        ],

    }

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "MINIGPT OUT-OF-DOMAIN GENERALIZATION EVALUATION\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Checkpoint step: {checkpoint['step']}\n"
        )

        file.write(
            f"Validation loss on Hamlet: "
            f"{checkpoint['validation_loss']:.6f}\n"
        )

        file.write(
            f"Modern-English mean loss: "
            f"{prediction_results['mean_cross_entropy']:.6f}\n"
        )

        file.write(
            f"Modern-English perplexity: "
            f"{prediction_results['perplexity']:.6f}\n\n"
        )

        file.write("NEXT-CHARACTER EVALUATION\n\n")

        for item in prediction_results["passages"]:

            file.write(
                f"Passage {item['passage_number']}\n"
                f"Loss: {item['mean_cross_entropy']:.6f}\n"
                f"{item['text']}\n\n"
            )

        file.write("\nGENERATION RESULTS\n")

        for index, item in enumerate(
            generation_results,
            start=1,
        ):

            file.write(
                f"\nPrompt {index}: {item['prompt']}\n"
            )

            file.write(
                f"Generated text:\n{item['generated_text']}\n"
            )

            file.write("-" * 60 + "\n")

    print("\n" + "=" * 68)
    print("GENERALIZATION EVALUATION COMPLETED")
    print("=" * 68)

    print("Text report:", OUTPUT_PATH)

    print("Metrics JSON:", METRICS_PATH)

    print("\nThe trained checkpoint was not modified.")

    print("=" * 68)


if __name__ == "__main__":
    main()
