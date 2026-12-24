from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Optional

import polars as pl
import torch


class BaseHelper(torch.nn.Module, ABC):
    """Base class for simple baseline recommenders ("helpers") whose scores are added to model logits.

    A helper produces a score for every item in the *encoded* item space (the same index space as the
    columns of SASRec logits: column `i` corresponds to item with index `i`, index 0 is padding).
    The final scores used for ranking are:

        logits + weight * helper_scores

    Subclasses must implement:
        * `fit` - estimate item scores from (encoded) interactions;
        * `get_scores` - return raw scores for a batch, tensor broadcastable to `(B, num_items)`.

    Args:
        weight (float, optional): multiplier for helper scores. Defaults to 1.0.
        log1p (bool, optional): apply `log(1 + x)` to raw scores before normalization
            (useful for heavy-tailed popularity counts). Defaults to True.
        normalization (Literal["none", "minmax", "zscore"], optional): normalization of scores along item axis,
            brings helper scores to the scale comparable with model logits. Defaults to "zscore".
        pad_token_id (int, optional): index of padding item, its score is never boosted. Defaults to 0.
    """

    requires_training = False

    def __init__(
        self,
        weight: float = 1.0,
        log1p: bool = True,
        normalization: Literal["none", "minmax", "zscore"] = "zscore",
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        if normalization not in ("none", "minmax", "zscore"):
            raise ValueError(f"Normalization {normalization!r} is not supported.")

        self.weight = weight
        self.log1p = log1p
        self.normalization = normalization
        self.pad_token_id = pad_token_id

        self.num_items: Optional[int] = None

    # === INTERFACE ===

    @abstractmethod
    def fit(
        self,
        interactions: pl.DataFrame,
        num_items: int,
        reference_times: Optional[pl.DataFrame] = None,
    ) -> BaseHelper:
        """Estimate item scores.

        Args:
            interactions (pl.DataFrame): interactions with items already encoded
                (see `SequentialDataModule.encode_items`).
            num_items (int): size of item space, must be equal to the number of columns in model logits.
            reference_times (Optional[pl.DataFrame], optional): time point t0 of recommendation request
                for each user (one row per user), used by time-aware helpers. Defaults to None.

        Returns:
            BaseHelper: fitted helper.
        """

    @abstractmethod
    def get_scores(self, batch: dict, items_idx_col: str) -> torch.Tensor:
        """Score candidate IDs with a trailing candidate axis, or the full catalog for None."""

    def add_full_scores(self, logits: torch.Tensor, batch: dict) -> None:
        """Add scores to fresh logits in place. Sparse helpers can override this."""
        logits.add_(self.get_scores({**batch, "candidates": None}, "candidates"), alpha=self.weight)
