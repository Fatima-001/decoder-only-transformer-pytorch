# Research Report: A Small Decoder-Only Transformer Implemented from Scratch

## Abstract

This project implements a compact decoder-only Transformer in PyTorch and investigates how embedding dimension, attention-head count, and network depth relate to next-character prediction quality, parameter count, and training time. An initial architecture screen used the Hamlet text corpus and compared seven configurations across three random seeds, producing 21 runs. The best configuration among those tested used a 96-dimensional embedding, four attention heads, and two Transformer layers. The selected configuration was then investigated on WikiText-2 using character-level tokenization. A separate byte-level BPE model was trained as an exploratory tokenizer comparison. The WikiText-2 character-level model obtained a sampled held-out test loss of 1.9509 (perplexity 7.04). Generated passages from both tokenizer approaches remained imperfect, demonstrating that next-unit prediction performance and coherent long-form generation are related but distinct outcomes.

## 1. Research question

**How do embedding dimension, attention-head count, and Transformer depth affect predictive performance, model complexity, and training efficiency in a small decoder-only Transformer language model?**

The investigation focuses on three architectural variables: embedding dimension (`d_model`), number of attention heads, and number of Transformer layers. The primary outcome is validation cross-entropy; parameter count and observed training time provide measures of model size and computational cost.

## 2. Model implementation

The project implements a decoder-only Transformer using PyTorch rather than fine-tuning a pretrained language model. Its main components are token embeddings, positional embeddings, masked multi-head causal self-attention, residual connections, pre-layer normalization, and feed-forward blocks with GELU activation. The model is trained autoregressively: given a context sequence, it predicts the next character or token. Generation repeatedly feeds predictions back into the model to form a continuation.

The project includes two tokenization approaches:

- **Character-level:** each character is a prediction unit. This was used for the initial Hamlet architecture screen and the main WikiText-2 model.
- **Byte-level BPE:** frequent byte/character sequences are merged into subword-like units. This was explored separately on WikiText-2.

The model is a language-modelling prototype. It is not designed or evaluated as a chatbot, question-answering system, or factual knowledge engine.

## 3. Data

### 3.1 Hamlet architecture-screening corpus

The initial corpus contained 175,592 characters. The recorded split contained 158,034 training characters and 17,558 validation characters. The character vocabulary contained 77 entries. This corpus provided a small, fixed setting for comparing architecture configurations.

### 3.2 WikiText-2 follow-up corpus

The follow-up experiment used the raw WikiText-2 train, validation, and test splits. The prepared character streams contained 10,905,941 training characters, 1,143,449 validation characters, and 1,287,089 test characters. The character tokenizer was fitted on the training split only; unseen validation/test characters were represented as unknown tokens. The vocabulary contained 1,014 entries.

The upstream files were obtained from the `Salesforce/wikitext` dataset repository at the pinned revision recorded in the data-preparation metadata. The source files were checksum-verified during preparation. The project does not redistribute the dataset. Verify the applicable upstream license and attribution terms before any redistribution or commercial use; the upstream metadata and README were recorded as inconsistent during preparation.

## 4. Experimental method

### 4.1 Architecture screen

Seven configurations were tested with three random seeds (42, 123, and 2026), for 21 runs in total. Configurations used the same per-seed training batches and evaluation batches to support a fair comparison. Reported validation loss and perplexity are the means across the three seeds; the reported standard deviation is the sample standard deviation. Training time is the observed mean wall-clock time and is hardware-dependent.

| Configuration | Embedding | Heads | Layers | Parameters | Mean validation loss | Sample SD | Mean perplexity | Mean time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B2 large embedding | 96 | 4 | 2 | 240,480 | 2.4372 | 0.0052 | 11.44 | 124.87 |
| C2 deeper | 64 | 4 | 3 | 161,152 | 2.4847 | 0.0062 | 12.00 | 146.57 |
| A2 more heads | 64 | 8 | 2 | 111,168 | 2.5041 | 0.0057 | 12.23 | 137.00 |
| Baseline | 64 | 4 | 2 | 111,168 | 2.5071 | 0.0073 | 12.27 | 99.52 |
| A1 fewer heads | 64 | 2 | 2 | 111,168 | 2.5117 | 0.0068 | 12.33 | 75.58 |
| C1 shallower | 64 | 4 | 1 | 61,184 | 2.5284 | 0.0071 | 12.53 | 45.69 |
| B1 smaller embedding | 32 | 4 | 2 | 31,008 | 2.6628 | 0.0033 | 14.34 | 69.60 |

### 4.2 Extended Hamlet training

The selected B2 configuration (embedding 96, four heads, two layers; 240,480 parameters for the Hamlet vocabulary) was trained for 5,000 steps. Its best recorded validation loss was 1.8244, corresponding to perplexity 6.20. This extended run is distinct from the three-seed architecture-screening averages above.

### 4.3 WikiText-2 character-level training and evaluation

The same architectural settings were trained for 5,000 steps on WikiText-2. Since the character vocabulary is larger, this model had 330,432 parameters. The best recorded training-run validation loss was 1.9478 (perplexity 7.01).

A separate fixed-seed sampled evaluation used 128 batches per split, each containing 16 sequences of context length 96. The evaluation excluded unknown target characters from cross-entropy and reported unknown targets and contexts separately. The resulting evaluation contained 196,582 valid validation targets and 196,592 valid test targets.

| Split | Mean sampled loss | Perplexity | Valid target characters | Unknown targets | Unknown context characters |
|---|---:|---:|---:|---:|---:|
| Validation | 1.9379 | 6.94 | 196,582 | 26 | 25 |
| Test | 1.9509 | 7.04 | 196,592 | 16 | 16 |

The test split was not used for gradient updates or checkpoint selection. These are sampled-window estimates, not full-corpus evaluations. The fixed evaluation protocol and the smaller validation evaluation used during training are distinct, so their values should not be conflated.

### 4.4 Exploratory byte-level BPE run

A byte-level BPE tokenizer was fitted on the WikiText-2 training text only, with target vocabulary size 2,048. The resulting encoded training stream contained 3,614,137 tokens. A model with embedding dimension 96, four heads, two layers, context length 96, and 429,696 parameters was trained for 5,000 steps. Its best recorded validation loss was 4.4421 and its token-level perplexity was 84.95; observed training time was approximately 1,238 seconds.

These BPE loss and perplexity values are measured per BPE token, whereas the character model predicts characters. They are therefore **not directly comparable**. A rigorous quantitative comparison would require a common normalization such as negative log-likelihood per byte/character evaluated over the same held-out text with carefully aligned context and target coverage. The current BPE experiment should be treated as exploratory, not as a controlled claim of superiority.

## 5. Results and interpretation

### 5.1 Architecture effects

Among the seven tested architectures, B2 (96-dimensional embeddings, four heads, two layers) had the lowest mean validation loss. Increasing embedding dimension from 32 to 96 coincided with a substantial reduction in mean validation loss in the tested configurations, at the cost of a larger parameter count. The three-layer 64-dimensional model improved mean validation loss relative to the 64-dimensional baseline but took longer to train. Changing the number of heads from four to eight gave a small validation improvement in this particular screen, while the two-head variant was slightly worse. The one-layer model was faster but had worse validation loss.

These findings apply only to the configurations, corpus, training procedure, and compute environment tested. They do not establish that a 96-dimensional model or a particular head count is universally optimal.

### 5.2 Predictive metrics versus generated text

The WikiText-2 character model achieved similar sampled validation and test results, suggesting that the measured predictive performance was not sharply different between these two sampled splits under the chosen protocol. However, generated passages remained imperfect, with malformed phrases, repetitions, and weak long-range coherence. The BPE samples showed recognizable article-like formatting and some word-level patterns, but also many invented words and repeated phrases.

A lower next-character/token prediction loss does not, by itself, establish fluent or factually reliable generation. This project demonstrates the implementation and empirical study of a small language model, not a general-purpose language assistant.

## 6. Limitations

1. The models are small and trained on limited data and compute compared with contemporary large language models.
2. The architecture screen covers seven hand-selected configurations; it is not an exhaustive search.
3. Each architecture-screening configuration was evaluated on three seeds. Other seeds or training settings may change the ranking.
4. Training-time comparisons are specific to the development machine and software environment.
5. The WikiText-2 held-out evaluation uses sampled windows rather than every position in each split.
6. Unknown characters are present in the WikiText-2 validation and test streams and are handled explicitly in the reported evaluation.
7. The character-level and BPE results use different prediction units. Their raw loss and perplexity values cannot be compared directly.
8. Generated text is not consistently coherent and must not be presented as reliable factual output.

## 7. Conclusion

The project successfully implements and evaluates a compact decoder-only Transformer from scratch. In the initial Hamlet architecture screen, the 96-dimensional, four-head, two-layer configuration achieved the best mean validation loss among the seven tested configurations across three seeds. Follow-up WikiText-2 experiments tested the selected architecture on a broader English corpus and reported sampled held-out validation and test metrics. A byte-level BPE model was also trained as an exploratory tokenizer investigation, but its raw token-level perplexity cannot be compared directly with the character-level model and its generated samples remained imperfect.

The main outcome is a reproducible educational research implementation with documented empirical trade-offs and limitations. Future work could include a controlled bits-per-byte tokenizer comparison, broader seed/configuration coverage, and improved training efficiency. These are future extensions, not completed findings.

## 8. Reproducibility records

The repository includes the following experimental records:

- `experiments/results/architecture_replicates/multi_seed_comparison.csv`
- `experiments/results/architecture_replicates/multi_seed_comparison.json`
- `experiments/results/extended_model_5000/`
- `experiments/results/wikitext2_extended_5000/`
- `experiments/results/wikitext2_bpe_5000/`

The WikiText-2 held-out evaluation is available as
`experiments/results/wikitext2_extended_5000/heldout_evaluation.json`.

Model checkpoints, raw datasets, processed tensors, and generated
`.txt` samples under `experiments/results/` are excluded from Git.
They remain local development artifacts. The corresponding selected
JSON and CSV experimental records are included in the repository.