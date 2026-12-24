from __future__ import annotations

import math
from typing import Optional

import logging
import numpy as np
import polars as pl
import torch

from .base_model import BaseHelper


class DecayPop(BaseHelper):
    def __init__(
        self,
        item_key: str = "item_id",
        day_key: str = "day",
        beta: float = 0.9,
        window_days: int = 30,
        pad_token_id: int = 0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(pad_token_id=pad_token_id, weight=weight)
        self.register_buffer("log_pop", None, persistent=False)
        self.register_buffer("popularity", None, persistent=False)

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
        items = batch[items_idx_col]
        if self.log_pop is None:
            return self.popularity if items is None else self.popularity[items]
        days = batch["request_day"] if "request_day" in batch else batch[f"labels.{self.day_key}"]
        if items is None:
            return self.log_pop[days]
        return self.log_pop[days.unsqueeze(-1), items]

    def daily_table(self, num_days: int) -> np.ndarray:
        """Decay popularity of every item for every reference day.

        Row `d` equals `popularity` from `fit` with `reference_day = d`:
            pop[d, i] = sum_{k=1..window_days} (1 - beta) * beta^(k-1) * x[d-k, i],
        so day `d` itself is never used (same as `enrich_dataset`).

        Args:
            num_days (int): number of rows, days `0 .. num_days-1` (day counted from start of data).

        Returns:
            np.ndarray: float32 array of shape `(num_days, num_items)`.
        """
        item, day = self.item_key, self.day_key

        rows = {
            d: (np.asarray(items, dtype=np.int64), np.asarray(shares))
            for d, items, shares in self.daily_shares.group_by(day).agg(item, "x").iter_rows()
        }

        table = np.zeros((num_days, self.num_items), dtype=np.float32)

        for d in range(num_days):
            for k in range(1, self.window_days + 1):
                if d - k in rows:
                    items, shares = rows[d - k]
                    table[d, items] += (1 - self.beta) * self.beta ** (k - 1) * shares

        row_sums = table.sum(axis=1, keepdims=True)

        table = np.divide(
            table,
            row_sums,
            out=np.zeros_like(table),
            where=row_sums > 0
        )
        logging.info(f'[DecayPop] Built table with shapes {table.shape}')
        return table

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