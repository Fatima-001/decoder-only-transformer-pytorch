
"""
Decoder-only Transformer language model.

Includes:
- Token and positional embeddings
- Pre-Layer Normalization
- Multi-head causal self-attention
- Residual connections
- GELU feed-forward networks
- Weight tying
- Autoregressive generation
- Optional attention-weight extraction

The original forward() interface remains backward compatible.
"""

import torch
import torch.nn.functional as F

from torch import Tensor, nn

from models.attention import MultiHeadCausalSelfAttention


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        self.network = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class TransformerBlock(nn.Module):
    """Pre-Layer Normalization Transformer block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.ln_1 = nn.LayerNorm(d_model)

        self.attention = MultiHeadCausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.ln_2 = nn.LayerNorm(d_model)

        self.feed_forward = FeedForward(
            d_model=d_model,
            dropout=dropout,
        )

    def forward(
        self,
        x: Tensor,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:

        if return_attention:
            attention_output, attention_weights = self.attention(
                self.ln_1(x),
                return_attention=True,
            )
        else:
            attention_output = self.attention(
                self.ln_1(x)
            )

        # First residual connection.
        x = x + attention_output

        # Second residual connection.
        x = x + self.feed_forward(
            self.ln_2(x)
        )

        if return_attention:
            return x, attention_weights

        return x


class DecoderOnlyTransformer(nn.Module):
    """
    Compact GPT-style decoder-only Transformer.

    Default forward:
        Returns (logits, loss).

    Optional attention extraction:
        Returns (logits, loss, attention_weights).

    Attention weights are returned as a list containing
    one tensor per Transformer layer.

    Each attention tensor has shape:
        (batch_size, num_heads, sequence_length, sequence_length)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        block_size: int = 96,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()

        if vocab_size <= 1:
            raise ValueError("vocab_size must be greater than 1.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.block_size = block_size
        self.tie_weights = tie_weights

        # Token embeddings.
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        # Learnable positional embeddings.
        self.position_embedding = nn.Embedding(
            block_size,
            d_model,
        )

        self.embedding_dropout = nn.Dropout(dropout)

        # Transformer blocks.
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)

        # Language modeling projection.
        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        self.apply(self._init_weights)

        # Tie token embedding and output projection weights.
        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize model parameters."""

        if isinstance(module, (nn.Linear, nn.Embedding)):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):

            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_attentions: bool = False,
    ):
        """
        Forward pass.

        Without attention extraction:
            logits, loss = model(idx)

        With attention extraction:
            logits, loss, attentions = model(
                idx,
                return_attentions=True
            )
        """

        if idx.ndim != 2:
            raise ValueError(
                "Input must have shape (batch_size, sequence_length)."
            )

        if idx.dtype != torch.long:
            raise TypeError(
                "Input token IDs must have dtype torch.long."
            )

        batch_size, sequence_length = idx.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError(
                "Batch and sequence dimensions must be nonzero."
            )

        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"block size {self.block_size}."
            )

        if torch.any(idx < 0) or torch.any(idx >= self.vocab_size):
            raise ValueError("Input contains an invalid token ID.")

        if targets is not None:

            if targets.shape != idx.shape:
                raise ValueError(
                    "Targets must have the same shape as input tokens."
                )

            if targets.dtype != torch.long:
                raise TypeError(
                    "Target token IDs must have dtype torch.long."
                )

            if torch.any(targets < 0) or torch.any(
                targets >= self.vocab_size
            ):
                raise ValueError("Targets contain an invalid token ID.")

        # Position indices.
        positions = torch.arange(
            sequence_length,
            device=idx.device,
        )

        # Combine token and positional embeddings.
        x = (
            self.token_embedding(idx)
            + self.position_embedding(positions)
        )

        x = self.embedding_dropout(x)

        all_attentions = [] if return_attentions else None

        # Transformer processing.
        for block in self.blocks:

            if return_attentions:

                x, attention_weights = block(
                    x,
                    return_attention=True,
                )

                all_attentions.append(attention_weights)

            else:

                x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )

        if return_attentions:
            return logits, loss, all_attentions

        return logits, loss

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Generate tokens autoregressively."""

        if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
            raise ValueError(
                "Input must be a nonempty 2D token tensor."
            )

        if idx.dtype != torch.long:
            raise TypeError(
                "Input token IDs must have dtype torch.long."
            )

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens cannot be negative."
            )

        if temperature <= 0:
            raise ValueError(
                "temperature must be positive."
            )

        if top_k is not None and top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if idx.device != next(self.parameters()).device:
            raise ValueError(
                "Input and model must be on the same device."
            )

        was_training = self.training

        self.eval()

        try:

            for _ in range(max_new_tokens):

                idx_cond = idx[:, -self.block_size:]

                logits, _ = self(idx_cond)

                logits = logits[:, -1, :]

                logits = logits / temperature

                if top_k is not None:

                    k = min(top_k, self.vocab_size)

                    values, _ = torch.topk(
                        logits,
                        k=k,
                    )

                    logits = logits.masked_fill(
                        logits < values[:, -1].unsqueeze(-1),
                        float("-inf"),
                    )

                probabilities = F.softmax(
                    logits,
                    dim=-1,
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                idx = torch.cat(
                    (idx, next_token),
                    dim=1,
                )

        finally:

            self.train(was_training)

        return idx
