from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn


class RecommenderModel(nn.Module, ABC):
    def __init__(self, num_items: int, embedding_dim: int, pad_token_id: int) -> None:
        super().__init__()

        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.pad_token_id = pad_token_id

        self.item_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=pad_token_id)
        self.item_embedding.weight.register_hook(self._freeze_padding_embedding_hook)

    def forward(
        self,
        inputs: Optional[torch.Tensor] = None,
        inputs_embeddings: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if inputs is not None:
            if inputs_embeddings is not None:
                raise ValueError("You cannot specify both `inputs` and `inputs_embeddings` at the same time.")

            inputs_embeddings = self.item_embedding(inputs)

        if inputs_embeddings is None:
            raise ValueError("You have to specify either `inputs` or `inputs_embeddings`.")

        return self._forward(inputs_embeddings, padding_mask, attention_mask, **kwargs,)

    @abstractmethod
    def _forward(
        self,
        inputs_embeddings: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor: ...

    def _freeze_padding_embedding_hook(self, grad: torch.Tensor) -> torch.Tensor:
        grad[self.pad_token_id] = 0.0
        return grad

    @torch.no_grad()
    def set_pretrained_item_embeddings(self, item_embeddings: torch.Tensor) -> None:
        self.item_embedding.weight.copy_(item_embeddings)
