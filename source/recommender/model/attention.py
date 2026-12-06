from typing import Optional

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout_p: float,
        is_causal: bool = False,
    ) -> None:
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "`embedding_dim` must be divisible by `num_heads`."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.is_causal = is_causal

        self.qkv_proj = nn.Linear(
            embedding_dim, embedding_dim * 3
        )
        self.out_proj = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        _, L, _ = x.shape

        if attention_mask is None:
            if padding_mask is not None or self.is_causal:
                attention_mask = torch.zeros(
                    1, 1, L, L,
                    dtype=x.dtype,
                    device=x.device,
                )
        else:
            attention_mask = self._sanitize_mask(
                attention_mask, x.dtype
            )

        if padding_mask is not None:
            padding_mask = self._sanitize_mask(
                padding_mask, x.dtype
            )

            attention_mask = (
                attention_mask + padding_mask[:, None, None, :]
            )

        if self.is_causal:
            causal_mask = torch.triu(
                torch.full(
                    (1, 1, L, L),
                    -torch.inf,
                    dtype=x.dtype,
                    device=x.device,
                ),
                diagonal=1,
            )

            attention_mask = attention_mask + causal_mask

        q, k, v = map(
            self._split_heads,
            self.qkv_proj(x).chunk(3, dim=-1),
        )

        attention_output = nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )

        return self.out_proj(
            attention_output.transpose(1, 2).flatten(-2)
        )

    def _sanitize_mask(
        self,
        mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:

        if torch.is_floating_point(mask):
            return mask.to(dtype)

        elif mask.dtype == torch.bool:
            return torch.zeros(
                mask.shape,
                dtype=dtype,
                device=mask.device,
            ).masked_fill_(mask, -torch.inf)

        else:
            raise TypeError(
                f"Only float and boolean masks are supported. "
                f"Found {mask.dtype!r}."
            )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(
            -1, (self.num_heads, -1)
        ).transpose(1, 2)


class TimeAwareSelfAttention(SelfAttention):
    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        position_k: torch.Tensor,
        position_v: torch.Tensor,
        time_k: torch.Tensor,
        time_v: torch.Tensor,
    ) -> torch.Tensor:

        _, L, _ = x.shape
        head_dim = self.embedding_dim // self.num_heads

        q, k, v = map(
            self._split_heads,
            self.qkv_proj(x).chunk(3, dim=-1),
        )

        position_k = self._split_heads(
            position_k.unsqueeze(0)
        ).to(q.dtype)

        position_v = self._split_heads(
            position_v.unsqueeze(0)
        ).to(v.dtype)

        time_k = self._split_time_heads(time_k).to(q.dtype)
        time_v = self._split_time_heads(time_v).to(v.dtype)

        # Attention scores
        content_scores = q @ k.transpose(-2, -1)

        position_scores = q @ position_k.transpose(-2, -1)

        time_scores = torch.einsum(
            "bhid,bhijd->bhij",
            q,
            time_k,
        )

        scores = (
            content_scores + position_scores + time_scores
        ) / head_dim**0.5

        # Attention masks
        if attention_mask is not None:
            scores = scores + self._sanitize_mask(
                attention_mask, scores.dtype
            )

        if padding_mask is not None:
            scores = scores + self._sanitize_mask(
                padding_mask, scores.dtype
            )[:, None, None, :]

        if self.is_causal:
            causal_mask = torch.ones(
                L, L,
                dtype=torch.bool,
                device=x.device,
            ).triu(diagonal=1)

            scores = scores.masked_fill(
                causal_mask, -torch.inf
            )

        # Prevent NaN in fully masked rows
        fully_masked = torch.isneginf(scores).all(
            dim=-1,
            keepdim=True,
        )

        scores = scores.masked_fill(fully_masked, 0.0)

        weights = torch.softmax(
            scores,
            dim=-1,
            dtype=torch.float32,
        ).to(v.dtype)

        weights = weights.masked_fill(fully_masked, 0.0)

        weights = nn.functional.dropout(
            weights,
            p=self.dropout_p,
            training=self.training,
        )

        # Attention output
        content_output = weights @ v

        position_output = weights @ position_v

        time_output = torch.einsum(
            "bhij,bhijd->bhid",
            weights,
            time_v,
        )

        attention_output = (
            content_output + position_output + time_output
        )

        return self.out_proj(
            attention_output.transpose(1, 2).flatten(-2)
        )

    def _split_time_heads(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return x.unflatten(
            -1, (self.num_heads, -1)
        ).permute(0, 3, 1, 2, 4)