from typing import Optional

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout_p: float, is_causal: bool = False) -> None:
        super(SelfAttention, self).__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("`embedding_dim` must be divisible by `num_heads`.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.is_causal = is_causal

        self.qkv_proj = nn.Linear(embedding_dim, embedding_dim * 3)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Note:
            For boolean masks `True` value indicates that corresponding position is not allowed to attend.
            Float masks are additive.

        Args:
            x (torch.Tensor): input tensor of shape (B, L, E).
            padding_mask (Optional[torch.Tensor]): if specified, must be of shape (B, L).
                Defaults to None.
            attention_mask (Optional[torch.Tensor]): if specified, must be broadcastable to shape (B, H, L, L).
                Defaults to None.

        Returns:
            torch.Tensor: attention output of shape (B, L, E).
        """
        _, L, _ = x.shape

        if attention_mask is None:
            if padding_mask is not None or self.is_causal:
                attention_mask = torch.zeros(1, 1, L, L, dtype=x.dtype, device=x.device)
        else:
            attention_mask = self._sanitize_mask(attention_mask, x.dtype)

        if padding_mask is not None:
            padding_mask = self._sanitize_mask(padding_mask, x.dtype)
            attention_mask = attention_mask + padding_mask[:, None, None, :]

        if self.is_causal:
            causal_mask = torch.triu(torch.full((1, 1, L, L), -torch.inf, dtype=x.dtype, device=x.device), diagonal=1)
            attention_mask = attention_mask + causal_mask

        q, k, v = map(self._split_heads, self.qkv_proj(x).chunk(3, dim=-1))
        attention_output = nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )  # fmt: skip

        return self.out_proj(attention_output.transpose(1, 2).flatten(-2))

    def _sanitize_mask(self, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if torch.is_floating_point(mask):
            return mask.to(dtype)
        elif mask.dtype == torch.bool:
            return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(mask, -torch.inf)
        else:
            msg = f"Only float and boolean masks are supported. Found {mask.dtype!r}."
            raise TypeError(msg)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input tensor of shape (B, L, E).

        Returns:
            torch.Tensor: tensor of shape (B, H, L, E // H).
        """
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
