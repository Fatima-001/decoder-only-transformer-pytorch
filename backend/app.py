
"""
MiniGPT Studio - Flask REST API
================================

Runs the locally trained MiniGPT model using its own PyTorch
checkpoint. No hosted inference APIs or pretrained models.

Endpoints:
    GET  /api/health
    GET  /api/model-info
    GET  /api/metrics
    POST /api/generate
    POST /api/attention

Development:
    python -m backend.app
"""

import json
import math
from pathlib import Path

import torch

from flask import Flask, jsonify, request

from models.tokenizer import CharacterTokenizer
from models.transformer import DecoderOnlyTransformer


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "checkpoints" / "wikitext2_extended_5000"
    / "wikitext2_B2_extended_5000_best.pt"
)

DEFAULT_TOKENIZER = (
    ROOT / "data" / "wikitext2" / "processed"
    / "tokenizer.json"
)

DEFAULT_METRICS = (
    ROOT / "experiments" / "results" / "wikitext2_extended_5000"
    / "wikitext2_B2_extended_5000_metrics.json"
)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model_artifacts(
    checkpoint_path: Path,
    tokenizer_path: Path,
):
    """
    Load our existing trained checkpoint and tokenizer.

    The model architecture is reconstructed from the
    configuration saved inside the checkpoint.
    """

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "model_state_dict",
        "model_config",
    }

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if not required_keys.issubset(checkpoint):
        raise ValueError(
            "Checkpoint is missing required model information."
        )

    model_config = checkpoint["model_config"]

    if not isinstance(model_config, dict):
        raise ValueError("Invalid model configuration.")

    model = DecoderOnlyTransformer(**model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    tokenizer = CharacterTokenizer.load(
        tokenizer_path
    )

    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match model vocabulary."
        )

    return model, tokenizer, checkpoint


# ============================================================
# APPLICATION FACTORY
# ============================================================

def create_app(
    checkpoint_path: Path | None = None,
    tokenizer_path: Path | None = None,
    metrics_path: Path | None = None,
    model=None,
    tokenizer=None,
    checkpoint_metadata: dict | None = None,
) -> Flask:

    app = Flask(__name__)

    # Limit incoming request body size.
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    checkpoint_path = Path(
        checkpoint_path or DEFAULT_CHECKPOINT
    )

    tokenizer_path = Path(
        tokenizer_path or DEFAULT_TOKENIZER
    )

    metrics_path = Path(
        metrics_path or DEFAULT_METRICS
    )

    # Either inject both artifacts for testing or load both
    # from the real checkpoint and tokenizer files.
    if (model is None) != (tokenizer is None):
        raise ValueError(
            "Model and tokenizer must be provided together."
        )

    if model is None:

        model, tokenizer, checkpoint = load_model_artifacts(
            checkpoint_path,
            tokenizer_path,
        )

    else:

        checkpoint = checkpoint_metadata or {}

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint metadata must be a dictionary.")

        model.eval()

    if not isinstance(model, DecoderOnlyTransformer):
        raise TypeError("Invalid MiniGPT model instance.")

    if not isinstance(tokenizer, CharacterTokenizer):
        raise TypeError("Invalid tokenizer instance.")

    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError(
            "Tokenizer and model vocabulary sizes do not match."
        )

    model_config = checkpoint.get("model_config", {
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "block_size": model.block_size,
    })

    training_config = checkpoint.get(
        "training_config", {}
    )

    checkpoint_info = {
        "step": checkpoint.get("step"),
        "validation_loss": checkpoint.get("validation_loss"),
        "parameter_count": checkpoint.get(
            "parameter_count",
            model.count_parameters(),
        ),
    }

    # Store loaded objects in the Flask application.
    app.extensions["minigpt"] = {
        "model": model,
        "tokenizer": tokenizer,
        "model_config": model_config,
        "training_config": training_config,
        "checkpoint_info": checkpoint_info,
        "metrics_path": metrics_path,
    }

    # ========================================================
    # HEALTH CHECK
    # ========================================================

    @app.get("/api/health")
    def health():

        return jsonify({
            "status": "ok",
            "model_loaded": True,
            "device": "cpu",
            "model": "MiniGPT",
        })

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    @app.get("/api/model-info")
    def model_info():

        state = app.extensions["minigpt"]

        current_model = state["model"]

        config = state["model_config"]

        training = state["training_config"]

        checkpoint_data = state["checkpoint_info"]

        return jsonify({

            "model_name": "MiniGPT",

            "architecture": "Decoder-only Transformer",

            "device": "cpu",

            "parameter_count": (
                current_model.count_parameters()
            ),

            "vocabulary_size": (
                state["tokenizer"].vocab_size
            ),

            "embedding_dimension": current_model.d_model,

            "attention_heads": current_model.num_heads,

            "transformer_layers": current_model.num_layers,

            "context_length": current_model.block_size,

            "training_steps": checkpoint_data["step"],

            "training_budget": training.get("max_steps"),

            "best_checkpoint_validation_loss": (
                checkpoint_data["validation_loss"]
            ),

            "dropout": config.get("dropout"),

            "training_optimizer": "AdamW",

            "inference_source": (
                "Locally trained PyTorch checkpoint"
            ),

        })

    # ========================================================
    # TRAINING METRICS
    # ========================================================

    @app.get("/api/metrics")
    def metrics():

        path = state = app.extensions["minigpt"]["metrics_path"]

        if not path.is_file():

            return jsonify({
                "error": "Training metrics file was not found."
            }), 404

        try:

            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            return jsonify(data)

        except (json.JSONDecodeError, OSError):

            return jsonify({
                "error": "Could not read training metrics."
            }), 500

    # ========================================================
    # TEXT GENERATION
    # ========================================================

    @app.post("/api/generate")
    def generate():

        state = app.extensions["minigpt"]

        current_model = state["model"]

        current_tokenizer = state["tokenizer"]

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):

            return jsonify({
                "error": "Request must contain a valid JSON object."
            }), 400

        prompt = payload.get("prompt")

        if not isinstance(prompt, str) or not prompt.strip():

            return jsonify({
                "error": "Please provide a non-empty text prompt."
            }), 400

        if len(prompt) > 1000:

            return jsonify({
                "error": "Prompt cannot exceed 1000 characters."
            }), 400

        max_new_tokens = payload.get("max_new_tokens", 100)

        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or not 1 <= max_new_tokens <= 200
        ):

            return jsonify({
                "error": "max_new_tokens must be between 1 and 200."
            }), 400

        temperature = payload.get("temperature", 0.8)

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.1 <= temperature <= 2.0
        ):

            return jsonify({
                "error": "Temperature must be between 0.1 and 2.0."
            }), 400

        top_k = payload.get("top_k", 10)

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= current_tokenizer.vocab_size
        ):

            return jsonify({
                "error": (
                    "top_k must be a positive integer no greater "
                    "than the vocabulary size."
                )
            }), 400

        seed = payload.get("seed")

        if seed is not None:

            if (
                isinstance(seed, bool)
                or not isinstance(seed, int)
                or not 0 <= seed <= 2**32 - 1
            ):

                return jsonify({
                    "error": "Seed must be an integer between 0 and 4294967295."
                }), 400

        try:

            prompt_ids = current_tokenizer.encode(prompt)

            input_ids = torch.tensor(
                prompt_ids,
                dtype=torch.long,
            ).unsqueeze(0)

            # Allow repeatable generation when a seed is supplied.
            if seed is not None:

                with torch.random.fork_rng(devices=[]):

                    torch.manual_seed(seed)

                    generated_ids = current_model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=float(temperature),
                        top_k=top_k,
                    )

            else:

                generated_ids = current_model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=float(temperature),
                    top_k=top_k,
                )

            generated_tokens = (
                generated_ids[0].tolist()
            )

            continuation_tokens = generated_tokens[
                len(prompt_ids):
            ]

            full_text = current_tokenizer.decode(
                generated_tokens
            )

            continuation = current_tokenizer.decode(
                continuation_tokens
            )

            unknown_count = prompt_ids.count(0)

            return jsonify({

                "model": "MiniGPT",

                "prompt": prompt,

                "generated_text": full_text,

                "continuation": continuation,

                "prompt_tokens": len(prompt_ids),

                "generated_tokens": len(continuation_tokens),

                "temperature": float(temperature),

                "top_k": top_k,

                "unknown_prompt_characters": unknown_count,

                "seed": seed,

            })

        except (RuntimeError, ValueError, TypeError) as exc:

            app.logger.exception("Text generation failed.")

            return jsonify({
                "error": "Text generation failed.",
                "detail": str(exc),
            }), 500

    # ========================================================
    # ATTENTION VISUALIZATION
    # ========================================================

    @app.post("/api/attention")
    def attention():

        state = app.extensions["minigpt"]

        current_model = state["model"]

        current_tokenizer = state["tokenizer"]

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):

            return jsonify({
                "error": "Request must contain a valid JSON object."
            }), 400

        prompt = payload.get("prompt")

        if not isinstance(prompt, str) or not prompt:

            return jsonify({
                "error": "Please provide a non-empty prompt."
            }), 400

        if len(prompt) > current_model.block_size:

            return jsonify({
                "error": (
                    f"Attention visualization supports at most "
                    f"{current_model.block_size} characters."
                )
            }), 400

        try:

            token_ids = current_tokenizer.encode(prompt)

            input_ids = torch.tensor(
                token_ids,
                dtype=torch.long,
            ).unsqueeze(0)

            with torch.inference_mode():

                logits, _, attentions = current_model(
                    input_ids,
                    return_attentions=True,
                )

            # Make special characters readable in the interface.
            token_labels = []

            for character, token_id in zip(prompt, token_ids):

                if token_id == 0:
                    label = "[UNK]"

                elif character == " ":
                    label = "␠"

                elif character == "\n":
                    label = "\\n"

                elif character == "\t":
                    label = "\\t"

                else:
                    label = character

                token_labels.append(label)

            # Convert layer tensors into JSON-compatible lists.
            layers = []

            for layer_index, weights in enumerate(attentions):

                layers.append({

                    "layer": layer_index + 1,

                    "heads": weights[0].cpu().tolist(),

                })

            return jsonify({

                "model": "MiniGPT",

                "tokens": token_labels,

                "sequence_length": len(token_ids),

                "number_of_layers": len(layers),

                "number_of_heads": current_model.num_heads,

                "layers": layers,

            })

        except (RuntimeError, ValueError, TypeError):

            app.logger.exception(
                "Attention extraction failed."
            )

            return jsonify({
                "error": "Could not extract attention weights."
            }), 500

    # ========================================================
    # REQUEST SIZE ERRORS
    # ========================================================

    @app.errorhandler(413)
    def request_too_large(error):

        return jsonify({
            "error": "Request body is too large."
        }), 413

    return app


# ============================================================
# LOCAL DEVELOPMENT SERVER
# ============================================================

if __name__ == "__main__":

    application = create_app()

    print("=" * 55)

    print("MINIGPT STUDIO BACKEND")

    print("Model: Custom PyTorch Transformer")

    print("Device: CPU")

    print("Address: http://127.0.0.1:5000")

    print("=" * 55)

    application.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
    )
