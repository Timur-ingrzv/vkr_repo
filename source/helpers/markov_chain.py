from __future__ import annotations

import polars as pl
import torch

from .base_model import BaseHelper


class MarkovChain(BaseHelper):
    """First-order transitions stored as sorted source * num_items + target keys."""

    requires_training = True

    def __init__(
        self,
        user_key: str = "uid",
        item_key: str = "item_id",
        timestamp_key: str = "timestamp",
        weight: float = 1.0,
        alpha: float = 1.0,
        max_time_gap: int = 1800,
        mask_token_id: int | None = None,
    ) -> None:
        super().__init__(weight=weight, log1p=False, normalization="none")
        if alpha <= 0 or max_time_gap < 0:
            raise ValueError("alpha must be positive and max_time_gap nonnegative")
        self.user_key = user_key
        self.item_key = item_key
        self.timestamp_key = timestamp_key
        self.alpha = alpha
        self.max_time_gap = max_time_gap
        self.mask_token_id = mask_token_id
        self.register_buffer("transition_keys", None, persistent=False)
        self.register_buffer("transition_scores", None, persistent=False)

    def fit(
        self,
        interactions: pl.DataFrame,
        num_items: int,
        reference_times: pl.DataFrame | None = None,
    ) -> MarkovChain:
        self.num_items = num_items
        user, item, time = self.user_key, self.item_key, self.timestamp_key
        target = pl.col(item).cast(pl.Int64)
        transitions = (
            interactions.select(user, item, time)
            .sort([user, time], maintain_order=True)
            .with_columns(
                source=target.shift(),
                gap=pl.col(time).cast(pl.Int64).diff(),
                same_user=pl.col(user) == pl.col(user).shift(),
            )
            .filter(
                pl.col("same_user"),
                pl.col("gap").is_between(0, self.max_time_gap),
                pl.col("source") != self.pad_token_id,
                target != self.pad_token_id,
            )
            .group_by(key=pl.col("source") * num_items + target)
            .len()
            .sort("key")
        )
        self.transition_keys = torch.tensor(transitions["key"].to_numpy(), dtype=torch.long)
        counts = torch.tensor(transitions["len"].to_numpy(), dtype=torch.float32)
        # Subtract log P(unseen | source) so unobserved transitions contribute zero.
        self.transition_scores = torch.log1p(counts / self.alpha)
        return self

    def _sources(self, batch: dict) -> torch.Tensor:
        if "labels" in batch and batch["labels"].ndim == 2:
            inputs = batch["inputs"].long()
            if self.mask_token_id is None:
                return inputs
            previous = torch.nn.functional.pad(inputs[:, :-1], (1, 0), value=self.pad_token_id)
            return previous.masked_fill(previous == self.mask_token_id, self.pad_token_id)
        return torch.tensor(
            [history[-1] if len(history) else self.pad_token_id for history in batch["history"]],
            device=self.transition_keys.device, dtype=torch.long,
        )

    def get_scores(self, batch: dict, items_idx_col: str) -> torch.Tensor:
        items = batch[items_idx_col]
        sources = self._sources(batch)
        if items is None:
            scores = self.transition_scores.new_zeros((*sources.shape, self.num_items))
            self._scatter(scores, sources, 1.0)
            return scores
        keys = sources.unsqueeze(-1) * self.num_items + items
        if not self.transition_keys.numel():
            return self.transition_scores.new_zeros(keys.shape)
        idx = torch.searchsorted(self.transition_keys, keys).clamp_max_(self.transition_keys.numel() - 1)
        return torch.where(self.transition_keys[idx] == keys, self.transition_scores[idx], 0.0)

    def add_full_scores(self, logits: torch.Tensor, batch: dict) -> None:
        self._scatter(logits, self._sources(batch), self.weight)

    def _scatter(self, logits: torch.Tensor, sources: torch.Tensor, weight: float) -> None:
        """Gather only observed outgoing edges for each row, including repeated sources."""
        starts = sources.flatten() * self.num_items
        lo = torch.searchsorted(self.transition_keys, starts)
        lengths = torch.searchsorted(self.transition_keys, starts + self.num_items) - lo
        rows = torch.arange(lo.numel(), device=lo.device).repeat_interleave(lengths)
        offsets = lo + lengths - lengths.cumsum(0)
        edges = offsets[rows] + torch.arange(rows.numel(), device=lo.device)
        columns = self.transition_keys[edges] - starts[rows]
        logits.view(-1, self.num_items)[rows, columns] += (weight * self.transition_scores[edges]).to(logits.dtype)
