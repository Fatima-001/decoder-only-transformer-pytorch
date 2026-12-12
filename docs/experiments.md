# Experiment Guide and Results Inventory

This file is a compact index of the completed experiments. The interpretation and limitations are in [`research_report.md`](research_report.md).

## Completed experiments

| Experiment | Data/tokenizer | Training/evaluation | Main result | Interpretation |
|---|---|---|---|---|
| Architecture screening | Hamlet / character | 7 configurations × 3 seeds = 21 runs | Best tested: d_model 96, 4 heads, 2 layers; mean validation loss 2.4372 | Main experiment addressing the architecture research question |
| Extended selected model | Hamlet / character | 5,000 training steps | Best validation loss 1.8244; perplexity 6.20 | Longer training of selected architecture; separate from screening averages |
| WikiText-2 pilot | WikiText-2 / character | 500 steps | Validation loss 2.4951; perplexity 12.12 | Pilot only; superseded by extended run |
| WikiText-2 extended | WikiText-2 / character | 5,000 training steps | Best validation loss 1.9478; perplexity 7.01 | Main broader-corpus experiment |
| WikiText-2 held-out sample | WikiText-2 / character | 128 batches per split; 16 × 96 per batch | Validation loss 1.9379; test loss 1.9509 | Sampled evaluation; not full-corpus scoring |
| WikiText-2 BPE | WikiText-2 / byte-level BPE | 2,048-token vocabulary; 5,000 steps | Validation loss 4.4421; token perplexity 84.95 | Exploratory; raw metrics not comparable with character model |

## Architecture screening summary

| Configuration | d_model | Heads | Layers | Parameters | Mean validation loss | SD | Mean perplexity | Mean time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2 large embedding | 96 | 4 | 2 | 240,480 | 2.4372 | 0.0052 | 11.44 | 124.87 |
| C2 deeper | 64 | 4 | 3 | 161,152 | 2.4847 | 0.0062 | 12.00 | 146.57 |
| A2 more heads | 64 | 8 | 2 | 111,168 | 2.5041 | 0.0057 | 12.23 | 137.00 |
| Baseline | 64 | 4 | 2 | 111,168 | 2.5071 | 0.0073 | 12.27 | 99.52 |
| A1 fewer heads | 64 | 2 | 2 | 111,168 | 2.5117 | 0.0068 | 12.33 | 75.58 |
| C1 shallower | 64 | 4 | 1 | 61,184 | 2.5284 | 0.0071 | 12.53 | 45.69 |
| B1 smaller embedding | 32 | 4 | 2 | 31,008 | 2.6628 | 0.0033 | 14.34 | 69.60 |

## Result files to consider publishing

Keep compact, useful artifacts such as:

- `experiments/results/architecture_replicates/multi_seed_comparison.csv`
- `experiments/results/architecture_replicates/multi_seed_comparison.json`
- Selected metrics JSON files for the Hamlet, WikiText-2 character, and BPE runs
- The sampled held-out evaluation JSON/text summary
- A small set of generated examples illustrating both strengths and limitations

Do **not** publish checkpoints, raw corpora, Parquet downloads, tokenized tensor files, virtual environments, or machine-specific temporary files.
