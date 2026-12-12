
"""Evaluate generation quality using the extended 5,000-step checkpoint."""

import torch
from pathlib import Path

from models.transformer import DecoderOnlyTransformer
from models.tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "extended_model_5000"
    / "B2_large_embedding_best.pt"
)

TOKENIZER_PATH = ROOT / "data" / "processed" / "tokenizer.json"

OUTPUT_DIR = ROOT / "experiments" / "results" / "extended_model_5000"

TEMPERATURES = [0.4, 0.6, 0.8]

PROMPTS = [
    "To be, or not to be",
    "The king",
]


def main():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(TOKENIZER_PATH)

    torch.set_num_threads(2)

    print("Loading extended B2 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)

    model = DecoderOnlyTransformer(
        **checkpoint["model_config"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Model loaded successfully.")
    print("Training step:", checkpoint["step"])
    print("Validation loss:", checkpoint["validation_loss"])
    print("Parameters:", checkpoint["parameter_count"])

    results = []

    for prompt_text in PROMPTS:

        prompt_ids = tokenizer.encode(prompt_text)

        if 0 in prompt_ids:
            raise ValueError(
                f"Unknown characters in prompt: {prompt_text}"
            )

        prompt = torch.tensor(
            prompt_ids,
            dtype=torch.long,
        ).unsqueeze(0)

        for temperature in TEMPERATURES:

            # Same random seed for comparable sampling tests.
            torch.manual_seed(1234)

            with torch.no_grad():

                generated = model.generate(
                    prompt,
                    max_new_tokens=160,
                    temperature=temperature,
                    top_k=10,
                )

            generated_text = tokenizer.decode(
                generated[0].tolist()
            )

            heading = (
                f"\nPROMPT: {prompt_text}\n"
                f"TEMPERATURE: {temperature}\n"
                + "-" * 55
                + "\n"
            )

            results.append(
                heading + generated_text + "\n"
            )

            print(heading)
            print(generated_text)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "generation_diagnostics_5000.txt"
    )

    output_path.write_text(
        "\n".join(results),
        encoding="utf-8",
    )

    print("\nDiagnostics saved:")
    print(output_path)


if __name__ == "__main__":
    main()
