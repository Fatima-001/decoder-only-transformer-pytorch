
# An Experimental Study of Architectural Scaling in a Small Decoder-Only Transformer

## 1. Project Overview

This project investigates the implementation and experimental evaluation of a compact decoder-only Transformer language model developed using PyTorch.

The model will be implemented from scratch without relying on pretrained Transformer architectures or Hugging Face model implementations.

The study focuses on understanding how architectural design choices influence language modeling performance, model complexity, and computational efficiency.

## 2. Primary Research Question

How do the number of attention heads, embedding dimension, and Transformer depth influence the language modeling performance, parameter efficiency, and computational cost of a compact decoder-only Transformer?

## 3. Research Objectives

1. Implement a decoder-only Transformer language model using PyTorch.
2. Develop scaled dot-product self-attention and multi-head attention.
3. Implement causal masking to prevent future-token information leakage.
4. Incorporate token embeddings, positional embeddings, residual connections, normalization, and feed-forward networks.
5. Train the model using autoregressive next-character prediction.
6. Investigate the effect of different architectural configurations.
7. Compare language modeling performance and computational efficiency.
8. Document the implementation and experimental results for reproducibility.


## 4. Dataset

Dataset: Hamlet by William Shakespeare.

Source: Folger Shakespeare Library, Folger Digital Texts.

Edition:
Edited by Barbara A. Mowat and Paul Werstine,
with Michael Poston and Rebecca Niles.

Official reading and download page:
https://www.folger.edu/explore/shakespeares-works/Hamlet/read/

Direct TXT source:
https://folger-main-site-assets.s3.amazonaws.com/uploads/2022/11/hamlet_TXT_FolgerShakespeare.txt

License: Creative Commons Attribution-NonCommercial
3.0 Unported (CC BY-NC 3.0).

License URL:
https://creativecommons.org/licenses/by-nc/3.0/

Task: Character-level autoregressive language modeling.

Preprocessing:
- Remove introductory metadata and character list.
- Retain the play beginning at ACT 1.
- Normalize line endings without changing the play's wording.
- Divide the cleaned text chronologically into training and validation portions.
- Construct the vocabulary using training text only.

Split:
- Approximately 90% training.
- Approximately 10% validation.

The raw source text will be retained locally and excluded from the public repository. Attribution and licensing information will accompany the dataset documentation.

No claims about language-modeling performance will be made until experiments have been conducted.


## 5. Model Architecture

The proposed architecture includes:

- Character-level tokenization
- Trainable token embeddings
- Learnable positional embeddings
- Scaled dot-product self-attention
- Multi-head attention
- Causal attention masking
- Pre-Layer Normalization
- Residual connections
- Position-wise feed-forward networks
- GELU activation
- Dropout regularization
- Final normalization layer
- Linear language modeling output layer

PyTorch will provide tensor operations, automatic differentiation, and basic neural network components. Attention calculations and Transformer block architecture will be implemented independently.

No pretrained model weights or complete pretrained Transformer architectures will be used.

## 6. Baseline Configuration

The initial hardware-adjusted baseline configuration is:

- Transformer layers: 2
- Attention heads: 4
- Embedding dimension: 64
- Context length: 96
- Batch size: 16
- Dropout: 0.1
- Optimizer: AdamW
- Training device: CPU

The configuration may be adjusted after initial performance and memory testing. Any modifications will be documented.

## 7. Experimental Design

Three architectural variables will be investigated independently.

### Experiment A: Attention Head Count

- 2 attention heads
- 4 attention heads
- 8 attention heads

Embedding dimension remains fixed at 64.

### Experiment B: Embedding Dimension

- 32 dimensions
- 64 dimensions
- 96 dimensions

Attention heads remain fixed at 4.

### Experiment C: Transformer Depth

- 1 Transformer layer
- 2 Transformer layers
- 3 Transformer layers

The embedding dimension remains fixed at 64 and attention heads at 4.

Each experiment changes one architectural variable while keeping other baseline settings fixed.

The initial experimental design contains seven unique configurations, including the shared baseline.

## 8. Training Methodology

Training will use:

- Autoregressive next-character prediction
- Cross-entropy loss
- AdamW optimization
- Backpropagation
- Gradient clipping
- Dropout regularization
- Fixed random seeds
- Training and validation monitoring
- Model checkpointing

The number of training steps and other relevant settings will be recorded for reproducibility.

## 9. Evaluation Metrics

The following metrics will be collected:

- Training loss
- Validation loss
- Perplexity
- Number of trainable parameters
- Training duration
- Processing throughput (characters per second)
- Qualitative generated text samples

Perplexity will be calculated as the exponential of average validation cross-entropy loss.

## 10. Research Hypotheses

H1: Increasing model depth may improve language modeling performance, although the computational cost may also increase.

H2: Larger embedding dimensions may increase representational capacity and parameter count, but may not consistently improve validation performance.

H3: Increasing attention head count may affect the model's ability to learn different token relationships, although additional heads will not necessarily produce better results.

## 11. Expected Contributions

The project aims to deliver:

- An independently implemented decoder-only Transformer.
- A documented implementation of multi-head self-attention.
- A reproducible experimental framework.
- An empirical comparison of architectural configurations.
- An analysis of performance and computational trade-offs.
- Training visualizations and generated text samples.

## 12. Limitations

This is a small-scale experimental study using a single English-language literary text and character-level tokenization.

Its results will not establish general performance across different languages, datasets, or large-scale language models.

Initial experiments may be exploratory. Additional random seeds and repeated experiments will be used when computational resources permit.

All findings will be reported using actual experimental results.

## 13. Reproducibility

The repository will contain:

- Source code
- Model configurations
- Dataset documentation
- Training scripts
- Evaluation scripts
- Unit tests
- Experiment logs
- Visualizations
- Dependency information
- Implementation documentation

The goal is to make the experiments understandable and reproducible by other researchers.
