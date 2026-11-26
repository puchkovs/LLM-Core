"""LLMCore decoder-only Transformer, independently composed from PyTorch primitives."""

import torch
from torch import nn
from torch.nn import functional as F

from llm_core.config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = d // config.num_heads
        self.dropout = config.dropout
        self.query = nn.Linear(d, d, bias=True)
        self.key = nn.Linear(d, d, bias=True)
        self.value = nn.Linear(d, d, bias=True)
        self.projection = nn.Linear(d, d, bias=True)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        q, k, v = (
            layer(hidden).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=float(self.dropout) if self.training else 0.0, is_causal=True
        )
        joined = attended.transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.residual_dropout(self.projection(joined))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.embedding_dim
        self.expand = nn.Linear(d, 4 * d, bias=True)
        self.activation = nn.GELU()
        self.project = nn.Linear(4 * d, d, bias=True)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.project(self.activation(self.expand(hidden))))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.embedding_dim)
        self.mlp = FeedForward(config)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.mlp(self.mlp_norm(hidden))


class LLMCore(nn.Module):
    """Return (logits, optional mean next-token loss) for already-shifted targets.

    Initialization: all embedding/linear weights N(0, 0.02²), linear biases zero,
    LayerNorm scale one and bias zero. The shared embedding/head is initialized once.
    No filesystem, pretrained weights or complete Transformer classes are involved.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise ValueError("config must be a validated ModelConfig")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.to(device=config.device, dtype=torch.float32)
        self.apply(self._initialize)

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            if module is not self.lm_head:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def count_parameters(self) -> int:
        """Count unique model parameters; the tied head is not counted twice."""
        return sum(parameter.numel() for parameter in self.parameters())

    def _validate_tokens(self, tokens: torch.Tensor, name: str) -> None:
        if not isinstance(tokens, torch.Tensor) or tokens.dtype != torch.long:
            raise ValueError(f"{name} must be an int64 torch tensor")
        if tokens.ndim != 2 or tokens.shape[0] < 1 or tokens.shape[1] < 1:
            raise ValueError(f"{name} must have nonempty shape (batch, sequence)")
        if tokens.shape[1] > self.config.context_length:
            raise ValueError(f"{name} exceeds the configured context_length")
        if tokens.device != self.token_embedding.weight.device:
            raise ValueError(f"{name} must be on the same device as model weights")
        if tokens.min().item() < 0 or tokens.max().item() >= self.config.vocab_size:
            raise ValueError(f"{name} contains token IDs outside the model vocabulary")

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._validate_tokens(tokens, "tokens")
        if targets is not None:
            self._validate_tokens(targets, "targets")
            if targets.shape != tokens.shape:
                raise ValueError(
                    "targets shape must equal tokens shape; shift targets before forward"
                )
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.embedding_dropout(
            self.token_embedding(tokens) + self.position_embedding(positions)
        )
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        return logits, loss
