# Decoder-Only Transformer in PyTorch: Architecture and Tokenization Experiments

A compact research implementation of a decoder-only Transformer language model built with PyTorch. The project focuses on implementing causal self-attention and studying how model dimensions, attention-head count, and depth affect next-token prediction, model size, and training cost.

**This is a language-modelling research prototype, not a chatbot or a production text-generation system.** Its objective is to predict the next character or token in a sequence and generate continuations. Generated passages are imperfect; this limitation is reported rather than hidden.

## Research question

How do embedding dimension, attention-head count, and Transformer depth affect predictive performance, model complexity, and training efficiency in a small decoder-only Transformer language model?

## What is implemented

- A decoder-only Transformer implemented in PyTorch, including token and positional embeddings, masked multi-head causal self-attention, residual connections, pre-layer normalization, and feed-forward blocks.
- Character-level tokenization and byte-level BPE tokenization.
- Autoregressive next-unit prediction and text continuation.
- Architecture experiments across seven configurations and three random seeds.
- A follow-up evaluation on WikiText-2, including a sampled held-out test evaluation.
- An exploratory comparison of character-level and BPE representations.
- Unit tests and a small Flask API (where configured in `backend/`).

## Main findings

The architecture screening comprised 21 runs (seven configurations × three seeds: 42, 123, and 2026). Among the configurations tested, the 96-dimensional, four-head, two-layer model achieved the lowest mean validation loss on the Hamlet screening task (2.4372; sample standard deviation 0.0052). It was the best of the tested configurations, not a claim of global optimality.

The selected configuration was then trained on WikiText-2 using character-level tokenization. In a fixed-seed sampled evaluation using 128 batches of 16 sequences with context length 96, the model achieved mean validation loss 1.9379 (perplexity 6.94) and mean test loss 1.9509 (perplexity 7.04). These are sampled-window results, not evaluations over every position in the complete corpus.

A separate byte-level BPE run used a vocabulary of 2,048 tokens and 5,000 training steps. Its validation loss and perplexity are measured per BPE token, so they must **not** be compared directly with character-level loss or perplexity. The generated BPE samples remained incoherent in places and repetitive. The BPE experiment is therefore exploratory, not evidence that BPE outperforms character-level tokenization.

See [`docs/research_report.md`](docs/research_report.md) and [`docs/experiments.md`](docs/experiments.md) for details and limitations.

## Repository layout

```text
models/                 Transformer, attention, and tokenizer implementations
training/               Training, experiment, and evaluation scripts
backend/                Optional Flask API
 tests/                 Automated tests
data/                   Dataset preparation code and dataset notes
docs/                   Research report, experiment notes, and publishing checklist
experiments/results/    Selected CSV/JSON metrics and generation samples
checkpoints/            Local model checkpoints (not committed)
.venv/                  Local Python environment (not committed)
```

The exact files in a checkout may differ as the project evolves. The `data/` folder should contain preparation code and documentation, not downloaded corpora or processed tensors.

## Environment

The project was developed with Python 3.12 and PyTorch on a CPU-only Windows laptop. GPU hardware is not required for the reported experiments, but training times will vary substantially by hardware.

Create and activate a virtual environment on Windows:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PyTorch installation requires a platform-specific CPU wheel, follow the official PyTorch installation selector and then install the remaining packages from `requirements.txt`.

## Data and reproducibility

Do not commit raw datasets, downloaded Parquet files, processed text/tensor files, checkpoints, or the virtual environment. Obtain the datasets from their original sources and follow the associated terms. See [`data/README.md`](data/README.md).

Run project commands from the repository root and use module execution so the project root is on Python's import path. Examples (after the required data files and dependencies are in place):

```cmd
python -m data.prepare_wikitext_data
python -m training.evaluate_wikitext_test
python -m pytest -q
```

Training commands are intentionally not listed as routine setup steps: the reported experiments are already complete, and reproducing them can take a substantial amount of time. Consult the corresponding script before launching a training run.

## Current limitations

- The models are small research models trained on limited corpora and compute.
- Generated text is not consistently coherent or factually reliable.
- The WikiText-2 held-out evaluation uses a reproducible sample of windows rather than every character position in the full split.
- The BPE and character-level objectives use different prediction units; raw cross-entropy and perplexity values are not directly comparable.
- This project does not provide a conversational assistant, factual question answering, or production-grade inference service.

## Tests

Run:

```cmd
python -m pytest -q
```

Record the actual result from the final checkout before claiming a test count or that all tests pass. Earlier development runs passed 64 tests, but the suite should be rerun after the final code and API changes.

## Citation and academic use

This repository documents an independent educational/research implementation. Dataset attribution and licensing information should be checked against the exact upstream dataset versions used. Do not redistribute source corpora or imply that the project owns the datasets.
