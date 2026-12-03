from typing import Optional

import torch
from transformers import BertConfig, BertModel

from .model import RecommenderModel


class BERT4RecModel(RecommenderModel):
    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        num_blocks: int = 2,
        num_heads: int = 2,
        intermediate_dim: Optional[int] = None,
        dropout_p: float = 0.1,
        max_length: int = 64,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__(num_items, embedding_dim, pad_token_id)

        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.max_length = max_length

        if intermediate_dim is None:
            intermediate_dim = embedding_dim * 4

        self.intermediate_dim = intermediate_dim

        self.bert = BertModel(
            BertConfig(
                vocab_size=1,
                hidden_size=embedding_dim,
                num_hidden_layers=num_blocks,
                num_attention_heads=num_heads,
                intermediate_size=intermediate_dim,
                hidden_dropout_prob=dropout_p,
                attention_probs_dropout_prob=dropout_p,
                max_position_embeddings=max_length,
            )
        )

    def _forward(
        self,
        inputs_embeddings: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],  # ignored
    ) -> torch.Tensor:
        if padding_mask is not None:
            # fix padding mask for consistency with Hugging Face format
            padding_mask = (~padding_mask).float()

        return self.bert(inputs_embeds=inputs_embeddings, attention_mask=padding_mask).last_hidden_state
