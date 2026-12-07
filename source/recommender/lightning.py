from typing import Literal, Optional, Sequence, Union

import polars as pl
import torch
import torch.nn as nn
from lightning import LightningModule

from .metrics import TorchEvaluator
from .model import RecommenderModel
from .utils import convert_to_polars


class SequentialRecommender(LightningModule):
    def __init__(
        self,
        model: RecommenderModel,
        learning_rate: float = 1e-3,
        top_k: Union[int, Sequence[int]] = (10, 50, 100),
        filter_seen: bool = True,
        feature_embeddings: Optional[nn.ModuleDict] = None,
        feature_aggregation_mode: Literal["concat", "mean", "sum"] = "concat",
        user_key: str = "user_id",
        item_key: str = "item_id",
        score_key: str = "score",
        day_key: Optional[str] = None,
        pop_weight: float = 1.0,
    ) -> None:
        super(SequentialRecommender, self).__init__()

        self.model = model

        self.learning_rate = learning_rate

        if not isinstance(top_k, Sequence):
            top_k = (top_k,)

        self.top_k = top_k
        self.max_k = max(top_k)
        self.filter_seen = filter_seen

        self.evaluator = TorchEvaluator(top_k, prefix="recommender-val-")

        self.feature_embeddings = feature_embeddings
        self.feature_aggregation_mode = feature_aggregation_mode

        if feature_embeddings is not None and feature_aggregation_mode == "concat":
            self.inputs_proj = self._init_inputs_proj()

        self.user_key = user_key
        self.item_key = item_key
        self.score_key = score_key

        # popularity prior: logits += pop_weight * log_pop[day of target, item], see `set_log_pop`
        self.day_key = day_key
        self.pop_weight = pop_weight
        # not persistent: table is rebuilt from data and not stored in checkpoints
        self.register_buffer("log_pop", None, persistent=False)

    def forward(self, batch: dict) -> torch.Tensor:
        inputs_embeddings = self.get_inputs_embeddings(batch)

        kwargs = {}

        if (
            getattr(self.model, "time_aware_enables", False)
            or getattr(self.model, "use_time_embeddings", False)
        ):
            if self.day_key is None:
                raise ValueError("day_key must be specified")

            kwargs["days"] = batch[f"inputs.{self.day_key}"]

        return self.model(
            inputs_embeddings=inputs_embeddings,
            padding_mask=batch.get("padding_mask"),
            attention_mask=batch.get("attention_mask"),
            **kwargs,
        )

    def training_step(self, batch: dict, batch_index: Optional[int] = None) -> dict:
        hidden_states = self(batch)
        labels = batch["labels"]

        if "neg_samples" in batch:
            logits = self._compute_sampled_logits(hidden_states, labels, batch["neg_samples"])

            if self.log_pop is not None:
                logits = logits + self.pop_weight * self._sampled_log_pop(batch, labels, batch["neg_samples"])

            labels = torch.where(labels == -100, labels, 0)
        else:
            logits = self._compute_full_logits(hidden_states)

            if self.log_pop is not None:
                logits = logits + self.pop_weight * self.log_pop[batch[f"labels.{self.day_key}"]]

        loss = nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1))
        self.log("recommender-train-loss", loss, prog_bar=True, on_step=True, batch_size=batch["inputs"].shape[0])

        return {"loss": loss, "hidden_states": hidden_states}

    def validation_step(self, batch: dict, batch_idx: Optional[int] = None) -> None:
        _, recommendations = self.recommend(batch)
        # batch_size = batch["inputs"].shape[0]

        self.evaluator.update(recommendations, batch["labels"])

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.evaluator.compute())
        self.evaluator.reset()

    def predict_step(self, batch: dict, batch_idx: Optional[int] = None) -> pl.DataFrame:
        scores, recommendations = self.recommend(batch)
        return convert_to_polars(
            {
                self.user_key: batch[self.user_key],
                self.item_key: recommendations,
                self.score_key: scores,
            }
        )

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.learning_rate,
            total_steps=self.trainer.estimated_stepping_batches,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def _compute_full_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.matmul(hidden_states, self.model.item_embedding.weight.T)

    def _compute_sampled_logits(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        neg_samples: torch.Tensor,
    ) -> torch.Tensor:
        neg_samples_embeddings = self.model.item_embedding(neg_samples)  # (B, N, E) or (N, E)
        neg_samples_logits = torch.einsum("...le,...ne->...ln", hidden_states, neg_samples_embeddings)  # (B, L, N)

        pos_samples = torch.where(labels != -100, labels, self.model.pad_token_id)
        pos_samples_embeddings = self.model.item_embedding(pos_samples)  # (B, L, E)
        pos_samples_logits = torch.sum(hidden_states * pos_samples_embeddings, dim=-1).unsqueeze(-1)  # (B, L, 1)

        return torch.cat((pos_samples_logits, neg_samples_logits), dim=-1)

    def set_log_pop(self, log_pop: torch.Tensor) -> None:
        """Set popularity prior added to logits.

        Args:
            log_pop (torch.Tensor): float tensor of shape `(num_days, num_items)`,
                `log_pop[d, i]` - log decay popularity of item `i` on day `d` (see `DecayPop.daily_table`).
        """
        self.log_pop = log_pop

    def _sampled_log_pop(self, batch: dict, labels: torch.Tensor, neg_samples: torch.Tensor) -> torch.Tensor:
        """Popularity prior aligned with `_compute_sampled_logits` output.

        Args:
            batch (dict): batch with `labels.{day_key}` of shape `(B, L)`.
            labels (torch.Tensor): item labels of shape `(B, L)`, -100 for ignored positions.
            neg_samples (torch.Tensor): negative items of shape `(N,)` or `(B, N)`.

        Returns:
            torch.Tensor: tensor of shape `(B, L, 1 + N)`, column 0 - positive item.
        """
        days = batch[f"labels.{self.day_key}"]  # (B, L)

        pos_samples = torch.where(labels != -100, labels, self.model.pad_token_id)
        pos_log_pop = self.log_pop[days, pos_samples].unsqueeze(-1)  # (B, L, 1)

        if neg_samples.dim() == 2:
            neg_samples = neg_samples.unsqueeze(1)  # (B, 1, N)

        neg_log_pop = self.log_pop[days.unsqueeze(-1), neg_samples]  # (B, L, N)

        return torch.cat((pos_log_pop, neg_log_pop), dim=-1)

    def _init_inputs_proj(self) -> nn.Linear:
        inputs_dim = self.model.embedding_dim

        for feature_embedding in self.feature_embeddings.values():
            inputs_dim += feature_embedding.embedding_dim

        return nn.Linear(inputs_dim, self.model.embedding_dim)

    def get_inputs_embeddings(self, batch: dict) -> torch.Tensor:
        inputs_embeddings = self.model.item_embedding(batch["inputs"])

        if self.feature_embeddings is None:
            return inputs_embeddings

        inputs_embeddings = [inputs_embeddings]

        for feature_key, feature_embedding in self.feature_embeddings.items():
            inputs_embeddings.append(feature_embedding(batch[f"inputs.{feature_key}"]))

        if self.feature_aggregation_mode == "concat":
            return self.inputs_proj(torch.cat(inputs_embeddings, dim=-1))
        elif self.feature_aggregation_mode == "mean":
            return torch.stack(inputs_embeddings).mean(dim=0)
        elif self.feature_aggregation_mode == "sum":
            return torch.stack(inputs_embeddings).sum(dim=0)

    def _recommend(self, logits: torch.Tensor, history: list[list[int]], k: int) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO:
        return torch.topk(logits, k)

    def recommend(self, batch: dict, k: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self(batch)[:, -1] @ self.model.item_embedding.weight.T

        if self.log_pop is not None:
            # eval: day of last (target) interaction; predict: day of ground truth interaction
            days = batch["request_day"] if "request_day" in batch else batch[f"labels.{self.day_key}"]
            logits = logits + self.pop_weight * self.log_pop[days]

        return self._recommend(logits, batch["history"], k if k is not None else self.max_k)

    @torch.no_grad()
    def init_weights(self, init_range: float = 0.02) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=init_range)

                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()

            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=init_range)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LayerNorm):
                nn.init.zeros_(module.bias)
                nn.init.ones_(module.weight)
