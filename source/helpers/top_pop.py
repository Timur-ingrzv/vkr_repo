
import math

import numpy as np
import polars as pl
import torch
from typing import Literal, Optional

from .helpers.base_model import BaseHelper
class TopPop(BaseHelper):
    def __init__(
        self,
        item_key: str = "item_id",
        day_key: str = "day",
        beta: float = 0.9,
        window_days: int = 30,
        weight: float = 1.0,
        log1p: bool = True,
        normalization: Literal["none", "minmax", "zscore"] = "zscore",
        pad_token_id: int = 0,
    ) -> None:
   

        self.item_key = item_key
        self.day_key = day_key
        self.beta = beta
        self.window_days = window_days

    def fit(
        self,
        interactions: pl.DataFrame,
        num_items: int,
        reference_day: int = None
    ) -> DecayPop:
        self.num_items = num_items
        self.reference_day = (
            interactions[day].max() + 1
            if reference_day is None
            else reference_day
        )

        popularity = (
            interactions
            .filter(
                (pl.col(self.day_key) < self.reference_day) &
                (pl.col(self.day_key) >= self.reference_day - self.window_days)
            )
            .group_by(self.item_key)
            .len()
            .with_columns(
                (
                    pl.col("len")
                    / pl.col("len").sum()
                ).alias("pop")
            )
        )

        scores = np.zeros(num_items, dtype=np.float32)
        scores[popularity[self.item_key].to_numpy()] = popularity["pop"].to_numpy()
        self.popularity = torch.from_numpy(scores)
        return self

    def get_scores(self, batch: dict, items_idx_col: str) -> torch.Tensor:
        items = batch[items_idx_col]
        return self.popularity[items]

  