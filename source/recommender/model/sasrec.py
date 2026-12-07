from typing import Literal, Optional

import torch
import torch.nn as nn

from .attention import SelfAttention, TimeAwareSelfAttention
from .feed_forward_network import (
    FeedForwardNetwork,
    SwiGLUFeedForwardNetwork,
)
from .model import RecommenderModel


class _SASRecBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        intermediate_dim: int,
        dropout_p: float,
        activation: Literal["relu", "gelu", "silu", "swiglu"],
        time_aware_enables: bool = False,
    ) -> None:
        super().__init__()

        self.time_aware_enables = time_aware_enables

        self.layer_norm1 = nn.LayerNorm(embedding_dim)

        attention_cls = (
            TimeAwareSelfAttention
            if time_aware_enables
            else SelfAttention
        )

        self.attention = attention_cls(
            embedding_dim,
            num_heads,
            dropout_p,
            is_causal=True,
        )

        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        if activation == "swiglu":
            self.ffn = SwiGLUFeedForwardNetwork(
                embedding_dim,
                intermediate_dim * 2 // 3,
                dropout_p,
            )
        else:
            self.ffn = FeedForwardNetwork(
                embedding_dim,
                intermediate_dim,
                dropout_p,
                activation,
            )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        time_embeddings: Optional[dict] = None,
    ) -> torch.Tensor:

        if self.time_aware_enables:
            x = x + self.attention(
                self.layer_norm1(x),
                padding_mask,
                attention_mask,
                **time_embeddings,
            )
        else:
            x = x + self.attention(
                self.layer_norm1(x),
                padding_mask,
                attention_mask,
            )

        x = x + self.ffn(self.layer_norm2(x))

        return x


class SASRecModel(RecommenderModel):
    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        num_blocks: int = 2,
        num_heads: int = 2,
        intermediate_dim: Optional[int] = None,
        dropout_p: float = 0.1,
        activation: Literal["relu", "gelu", "silu", "swiglu"] = "relu",
        max_length: int = 64,
        pad_token_id: int = 0,
        time_aware_enables: bool = False,
        time_span: int = 90,
        use_time_embeddings: bool = False,
    ) -> None:
        super().__init__(
            num_items=num_items,
            embedding_dim=embedding_dim,
            pad_token_id=pad_token_id,
        )

        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.activation = activation
        self.max_length = max_length

        self.time_aware_enables = time_aware_enables
        self.time_span = time_span
        self.use_time_embeddings = use_time_embeddings

        if time_aware_enables and use_time_embeddings:
            raise ValueError(
                "time_aware_enables and use_time_embeddings "
                "cannot be enabled simultaneously"
            )

        if (time_aware_enables or use_time_embeddings) and time_span < 0:
            raise ValueError("time_span must be non-negative")

        if intermediate_dim is None:
            intermediate_dim = embedding_dim * 4

        self.intermediate_dim = intermediate_dim

        if self.time_aware_enables:
            self.position_k_embedding = nn.Embedding(
                max_length,
                embedding_dim,
            )

            self.position_v_embedding = nn.Embedding(
                max_length,
                embedding_dim,
            )

            self.time_k_embedding = nn.Embedding(
                time_span + 1,
                embedding_dim,
            )

            self.time_v_embedding = nn.Embedding(
                time_span + 1,
                embedding_dim,
            )

        else:
            self.position_embedding = nn.Embedding(
                max_length,
                embedding_dim,
            )

            if self.use_time_embeddings:
                self.time_embedding = nn.Embedding(
                    time_span + 1,
                    embedding_dim,
                )

        self.embedding_dropout = nn.Dropout(p=dropout_p)
        self.blocks = nn.ModuleList()
        self.layer_norm = nn.LayerNorm(embedding_dim)

        for _ in range(num_blocks):
            self.blocks.append(
                _SASRecBlock(
                    embedding_dim,
                    num_heads,
                    intermediate_dim,
                    dropout_p,
                    activation,
                    time_aware_enables=time_aware_enables,
                )
            )

    def _compute_time_intervals(
        self,
        days: torch.Tensor,
    ) -> torch.Tensor:
        """
        (B, L) -> (B, L, L)
        """
        days = days.long()

        return (
            days.unsqueeze(-1) - days.unsqueeze(-2)
        ).abs().clamp(max=self.time_span)

    def _get_time_embeddings(
        self,
        days: torch.Tensor,
        positions: torch.Tensor,
    ) -> dict:

        time_intervals = self._compute_time_intervals(days)

        return {
            "position_k": self.embedding_dropout(
                self.position_k_embedding(positions)
            ),
            "position_v": self.embedding_dropout(
                self.position_v_embedding(positions)
            ),
            "time_k": self.embedding_dropout(
                self.time_k_embedding(time_intervals)
            ),
            "time_v": self.embedding_dropout(
                self.time_v_embedding(time_intervals)
            ),
        }

    def _get_time_gap_embeddings(
        self,
        days: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        (B, L) -> (B, L, E)
        """
        days = days.long()

        time_gaps = torch.diff(
            days,
            dim=-1,
            prepend=days[:, :1],
        ).clamp(min=0, max=self.time_span)

        valid_gaps = torch.ones_like(
            days,
            dtype=torch.bool,
        )

        valid_gaps[:, 0] = False

        if padding_mask is not None:
            pad_mask = (
                padding_mask
                if padding_mask.dtype == torch.bool
                else torch.isneginf(padding_mask)
            )

            valid_gaps = valid_gaps & ~pad_mask
            valid_gaps[:, 1:] &= ~pad_mask[:, :-1]

        time_embeddings = self.time_embedding(time_gaps)

        return time_embeddings.masked_fill(
            ~valid_gaps.unsqueeze(-1),
            0.0,
        )

    def _forward(
        self,
        inputs_embeddings: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        days: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        x = inputs_embeddings * self.embedding_dim**0.5

        positions = torch.arange(
            x.shape[1],
            dtype=torch.long,
            device=x.device,
        )

        time_embeddings = None
        pad_mask = None

        if self.time_aware_enables or self.use_time_embeddings:
            if days is None:
                raise ValueError(
                    "days must be provided for time-aware modeling"
                )

            if days.shape != x.shape[:2]:
                raise ValueError(
                    "days must have shape (B, L)"
                )

            days = days.to(x.device)

        if self.time_aware_enables:
            time_embeddings = self._get_time_embeddings(
                days,
                positions,
            )

            if padding_mask is not None:
                pad_mask = (
                    padding_mask
                    if padding_mask.dtype == torch.bool
                    else torch.isneginf(padding_mask)
                ).unsqueeze(-1)

        else:
            x = x + self.position_embedding(positions)

            if self.use_time_embeddings:
                x = x + self._get_time_gap_embeddings(
                    days,
                    padding_mask,
                )

        x = self.embedding_dropout(x)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask, 0.0)

        for block in self.blocks:
            x = block(
                x,
                padding_mask,
                attention_mask,
                time_embeddings,
            )

            if pad_mask is not None:
                x = x.masked_fill(pad_mask, 0.0)

        x = self.layer_norm(x)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask, 0.0)

        return x