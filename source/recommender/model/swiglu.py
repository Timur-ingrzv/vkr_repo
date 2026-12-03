import torch
import torch.nn as nn


class SwiGLU(nn.Module):
    """Optimized SwiGLU activation function.

    Adopted from paper "GLU Variants Improve Transformer".

    See https://arxiv.org/pdf/2002.05202 for details.
    """

    def __init__(self, embedding_dim: int, intermediate_dim: int) -> None:
        super().__init__()

        self.wv_proj = nn.Linear(embedding_dim, intermediate_dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_w, x_v = self.wv_proj(x).chunk(2, dim=-1)
        return nn.functional.silu(x_w) * x_v
