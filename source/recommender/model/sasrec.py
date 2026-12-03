from typing import Literal, Optional

import torch
import torch.nn as nn

from .attention import SelfAttention
from .feed_forward_network import FeedForwardNetwork, SwiGLUFeedForwardNetwork
from .model import RecommenderModel


class _SASRecBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        intermediate_dim: int,
        dropout_p: float,
        activation: Literal["relu", "gelu", "silu", "swiglu"],
    ) -> None:
        super(_SASRecBlock, self).__init__()

        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.attention = SelfAttention(embedding_dim, num_heads, dropout_p, is_causal=True)

        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        if activation == "swiglu":
            # NOTE: use 2/3 of intermediate_dim to maintain same parameter count as in standard FFN
            self.ffn = SwiGLUFeedForwardNetwork(embedding_dim, intermediate_dim * 2 // 3, dropout_p)
        else:
            self.ffn = FeedForwardNetwork(embedding_dim, intermediate_dim, dropout_p, activation)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attention(self.layer_norm1(x), padding_mask, attention_mask)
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
    ) -> None:
        """Self-Attentive Sequential Recommendation model from https://arxiv.org/pdf/1808.09781.

        Args:
            num_items (int): number of items.
            embedding_dim (int): dimensionality of item embeddings.
            num_blocks (int, optional): number of transformer blocks.
                Defaults to 2.
            num_heads (int, optional): number of attention heads.
                Defaults to 2.
            intermediate_dim (Optional[int], optional): dimensionality of feed-forward layers.
                Defaults to None.
            dropout_p (float, optional): dropout probability.
                Defaults to 0.1.
            activation (Literal["relu", "gelu", "silu", "swiglu"], optional): activation function used in feed-forward network.
                Defaults to "relu".
            max_length (int, optional): maximum sequence length.
                Defaults to 64.
            pad_token_id (int, optional): padding token id.
                Defaults to 0.
        """
        super(SASRecModel, self).__init__(
            num_items=num_items,
            embedding_dim=embedding_dim,
            pad_token_id=pad_token_id,
        )

        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.activation = activation
        self.max_length = max_length

        if intermediate_dim is None:
            intermediate_dim = embedding_dim * 4

        self.intermediate_dim = intermediate_dim

        self.position_embedding = nn.Embedding(max_length, embedding_dim)
        self.embedding_dropout = nn.Dropout(p=dropout_p)
        self.blocks = nn.ModuleList()
        self.layer_norm = nn.LayerNorm(embedding_dim)

        for _ in range(num_blocks):
            self.blocks.append(_SASRecBlock(embedding_dim, num_heads, intermediate_dim, dropout_p, activation))

    def _forward(
        self,
        inputs_embeddings: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = inputs_embeddings

        x *= self.embedding_dim**0.5
        x += self.position_embedding(torch.arange(x.shape[1], dtype=torch.long, device=x.device))
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x, padding_mask, attention_mask)

        return self.layer_norm(x)
