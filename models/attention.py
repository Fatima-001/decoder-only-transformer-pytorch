
"""
Attention mechanisms for a decoder-only Transformer.

Implements:
1. Scaled dot-product attention.
2. Multi-head causal self-attention.

Attention calculations are implemented explicitly using PyTorch tensor
operations rather than a prebuilt Transformer architecture.
"""

import math

import torch
from torch import Tensor, nn


class ScaledDotProductAttention(nn.Module):
    """
    Computes scaled dot-product attention.

    Input shapes:
        query: (..., query_length, head_dim)
        key:   (..., key_length, head_dim)
        value: (..., key_length, value_dim)

    Boolean mask convention:
        True  = position is blocked
        False = position is allowed
    """

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:

        if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
            raise ValueError("Query, key and value must have at least 2 dimensions.")

        if query.shape[:-2] != key.shape[:-2]:
            raise ValueError("Query and key batch dimensions must match.")

        if key.shape[:-2] != value.shape[:-2]:
            raise ValueError("Key and value batch dimensions must match.")

        if query.shape[-1] != key.shape[-1]:
            raise ValueError("Query and key feature dimensions must match.")

        if key.shape[-2] != value.shape[-2]:
            raise ValueError("Key and value sequence lengths must match.")

        if query.device != key.device or key.device != value.device:
            raise ValueError("Query, key and value must be on the same device.")

        # Step 1: Calculate similarity scores.
        scores = torch.matmul(query, key.transpose(-2, -1))

        # Step 2: Scale scores to stabilize softmax.
        scores = scores / math.sqrt(query.shape[-1])

        # Step 3: Apply the optional attention mask.
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool:
                raise TypeError("Attention mask must have boolean dtype.")

            scores = scores.masked_fill(
                attn_mask,
                float("-inf"),
            )

        # Step 4: Normalize scores into attention probabilities.
        attention_weights = torch.softmax(scores, dim=-1)

        # Step 5: Apply dropout to attention probabilities.
        dropped_weights = self.dropout(attention_weights)

        # Step 6: Compute weighted values.
        output = torch.matmul(dropped_weights, value)

        return output, attention_weights


class MultiHeadCausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention for autoregressive language modeling.

    Input:
        x: (batch_size, sequence_length, d_model)

    Output:
        output: (batch_size, sequence_length, d_model)

    Optionally returns attention weights:
        (batch_size, num_heads, sequence_length, sequence_length)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:

        super().__init__()

        if d_model <= 0 or num_heads <= 0:
            raise ValueError("d_model and num_heads must be positive.")

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Project input embeddings into query, key and value vectors.
        self.qkv_projection = nn.Linear(
            d_model,
            3 * d_model,
            bias=bias,
        )

        self.attention = ScaledDotProductAttention(
            dropout=dropout
        )

        # Combine outputs from all attention heads.
        self.output_projection = nn.Linear(
            d_model,
            d_model,
            bias=bias,
        )

        self.output_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, sequence_length, d_model)."
            )

        batch_size, sequence_length, embedding_dim = x.shape

        if embedding_dim != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"received {embedding_dim}."
            )

        if sequence_length == 0:
            raise ValueError("Sequence length must be greater than zero.")

        # Step 1: Generate Q, K and V using a single projection.
        qkv = self.qkv_projection(x)

        # Shape: (B, T, 3, H, head_dim)
        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim,
        )

        # Shape: (3, B, H, T, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        query, key, value = qkv.unbind(dim=0)

        # Step 2: Build a causal mask.
        # True indicates a future position that must be blocked.
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        # Step 3: Calculate multi-head causal attention.
        attention_output, attention_weights = self.attention(
            query,
            key,
            value,
            attn_mask=causal_mask,
        )

        # Step 4: Recombine all attention heads.
        attention_output = attention_output.transpose(1, 2).contiguous()

        attention_output = attention_output.view(
            batch_size,
            sequence_length,
            self.d_model,
        )

        # Step 5: Apply the final output projection.
        output = self.output_projection(attention_output)

        output = self.output_dropout(output)

        if return_attention:
            return output, attention_weights

        return output
