import math

import numpy as np
import polars as pl
import torch
from typing import Literal, Optional

from .helpers.base_model import BaseHelper

class DecayPop(BaseHelper):
    def __init__(
        self,
        item_key: str = "item_id",
        day_key: str = "day",
        beta: float = 0.9,
        window_days: int = 30,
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
        reference_times: Optional[pl.DataFrame] = None,
    ) -> DecayPop:
        self.num_items = num_items

        item, day = self.item_key, self.day_key

        self.daily_shares = (
            interactions
            .group_by(item, day)
            .len()
            .with_columns(
                (
                    pl.col("len")
                    / pl.col("len").sum().over(day)
                ).alias("x")
            )
            .select(item, day, "x")
            .sort(day)
        )

        self.reference_day = (
            interactions[day].max() + 1
            if reference_times is None
            else reference_times[day].max()
        )

        days_ago = self.reference_day - pl.col(day)

        popularity = (
            self.daily_shares
            .filter(
                pl.col(day).is_between(
                    self.reference_day - self.window_days,
                    self.reference_day,
                    closed="left",
                )
            )
            .group_by(item)
            .agg(
                (
                    (1 - self.beta)
                    * self.beta ** (days_ago - 1)
                    * pl.col("x")
                ).sum().alias("pop")
            )
        )

        scores = np.zeros(self.num_items, dtype=np.float32)
        scores[popularity[item].to_numpy()] = popularity["pop"].to_numpy()
        self.popularity = torch.from_numpy(scores)
        return self

    def get_scores(self, batch: dict, items_idx_col: str) -> torch.Tensor:
        items = batch['items_idx_col']
        return self.popularity[items]

    def enrich_dataset(self, data: pl.DataFrame) -> pl.DataFrame:
        item, day = self.item_key, self.day_key

        log_beta = math.log(self.beta)

        prefix_sums = (
            self.daily_shares
            .sort(day)
            .select(
                item,
                pl.col(day).cast(pl.Int64),
                (
                    pl.col("x")
                    * (-log_beta * pl.col(day)).exp()
                )
                .cum_sum()
                .over(item)
                .alias("__prefix_sum"),
            )
        )

        queries = (
            data
            .select(item, day)
            .with_row_index("__row")
            .with_columns(pl.col(day).cast(pl.Int64))
            .with_columns(
                (pl.col(day) - self.window_days).alias("__lo")
            )
        )

        def prefix(on: str) -> pl.Series:
            right = (
                prefix_sums.rename({day: on})
                if on != day
                else prefix_sums
            )

            joined = queries.select(
                "__row", item, on
            ).sort(on).join_asof(
                right.sort(on),
                on=on,
                by=item,
                strategy="backward",
                allow_exact_matches=False,
                check_sortedness=False,
            )
    
            return (
                joined
                .sort("__row")
                .get_column("__prefix_sum")
                .fill_null(0.0)
            )

        window_sum = prefix(day) - prefix("__lo")

        scale = (
            (1 - self.beta)
            * (log_beta * (queries[day] - 1)).exp()
        )

        return data.with_columns(
            (scale * window_sum)
            .clip(lower_bound=0.0)
            .alias("pop_decay")
        )