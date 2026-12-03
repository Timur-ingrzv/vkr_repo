from typing import Literal

import torch
import torch.nn as nn

from .swiglu import SwiGLU


class FeedForwardNetwork(nn.Module):
    AVAILABLE_ACTIVATIONS = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }

    def __init__(
        self,
        embedding_dim: int,
        intermediate_dim: int,
        dropout_p: float,
        activation: Literal["relu", "gelu", "silu"],
    ) -> None:
        super().__init__()

        if activation not in self.AVAILABLE_ACTIVATIONS:
            raise ValueError(f"Activation {activation!r} is not supported.")
        else:
            activation_cls = self.AVAILABLE_ACTIVATIONS[activation]

        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, intermediate_dim),
            activation_cls(),
            nn.Dropout(p=dropout_p),
            nn.Linear(intermediate_dim, embedding_dim),
            nn.Dropout(p=dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SwiGLUFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        intermediate_dim: int,
        dropout_p: float,
    ) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            SwiGLU(embedding_dim, intermediate_dim),
            nn.Dropout(p=dropout_p),
            nn.Linear(intermediate_dim, embedding_dim),
            nn.Dropout(p=dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
