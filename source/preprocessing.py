from __future__ import annotations

import logging
import pickle
from typing import Optional, Sequence

import polars as pl


def subsample(
    data: pl.DataFrame,
    num_users: int,
    user_key: str = "user_id",
    seed: Optional[int] = None,
) -> pl.DataFrame:
    """Subsample ... .

    Args:
        data (pl.DataFrame): _description_
        num_users (int): _description_
        user_key (str, optional): _description_. Defaults to "user_id".
        seed (Optional[int], optional): _description_. Defaults to None.

    Returns:
        pl.DataFrame: _description_
    """
    users = data[user_key].unique().sort().sample(num_users, seed=seed)
    return data.filter(pl.col(user_key).is_in(users))


def merge_consecutive_duplicates(
    data: pl.DataFrame,
    aggregation: Sequence[pl.Expr],
    user_key: str = "user_id",
    item_key: str = "item_id",
    timestamp_key: str = "timestamp",
) -> pl.DataFrame:
    """Merge consecutive duplicates in the data.

    Args:
        data (pl.DataFrame): _description_
        aggregation (Sequence[pl.Expr]): _description_
        user_key (str, optional): _description_. Defaults to "user_id".
        item_key (str, optional): _description_. Defaults to "item_id".
        timestamp_key (str, optional): _description_. Defaults to "timestamp".

    Returns:
        pl.DataFrame: _description_
    """
    logging.info(f"Started merging consecutive duplicates. Initial height is {data.height:_}.")

    data = (
        data.sort(user_key, timestamp_key)
        .with_columns(
            ((pl.col(item_key) != pl.col(item_key).shift()).fill_null(True).cum_sum())
            .over(user_key)
            .alias("__consecutive_series_id")
        )
        .group_by(user_key, "__consecutive_series_id")
        .agg(aggregation)
        .drop("__consecutive_series_id")
    )

    logging.info(f"Finished merging consecutive duplicates. Final height is {data.height:_}.")

    return data


def filter_by_count(data: pl.DataFrame, key: str, min_count: int) -> pl.DataFrame:
    """
    Filter out entries with a total count lower than the minimum count.

    Args:
        data (pl.DataFrame): _description_
        key (str): _description_
        min_count (int): _description_

    Returns:
        pl.DataFrame: _description_
    """
    return data.filter(pl.len().over(key) >= min_count)


def apply_n_core_filtering(
    data: pl.DataFrame,
    min_count: Optional[int] = None,
    user_min_count: Optional[int] = None,
    item_min_count: Optional[int] = None,
    user_key: str = "user_id",
    item_key: str = "item_id",
) -> pl.DataFrame:
    """
    Apply N-core filtering to the data by iteratively removing users and items
    with interaction counts below the specified thresholds.

    Args:
        data (pl.DataFrame): _description_
        min_count (Optional[int], optional): _description_. Defaults to None.
        user_min_count (Optional[int], optional): _description_. Defaults to None.
        item_min_count (Optional[int], optional): _description_. Defaults to None.
        user_key (str, optional): _description_. Defaults to "user_id".
        item_key (str, optional): _description_. Defaults to "item_id".

    Returns:
        pl.DataFrame: _description_
    """
    if min_count is None:
        if (user_min_count is None) or (item_min_count is None):
            raise ValueError("You must specify both `user_min_count` and `item_min_count` when `min_count` is omitted.")
    else:
        if (user_min_count is not None) or (item_min_count is not None):
            logging.warning(
                "Any specified `user_min_count` and/or `item_min_count` will be "
                "overridden because `min_count` is provided."
            )

        user_min_count, item_min_count = min_count, min_count

    logging.info(f"Started N-core filtering. Initial is {data.height:_}.")
    height = None

    while height != data.height:
        height = data.height

        data = filter_by_count(data, item_key, item_min_count)
        data = filter_by_count(data, user_key, user_min_count)

    logging.info(f"Finished N-core filtering. Final height is {data.height:_}.")

    return data


class FeatureEncoder:
    def __init__(self, feature_keys: Sequence[str] = (), bias: int = 1) -> None:
        self.feature_keys = feature_keys
        self.bias = bias

    def fit(self, data: pl.DataFrame) -> FeatureEncoder:
        feature_mappings = {}

        for key in self.feature_keys:
            feature_mappings[key] = {
                value: index + self.bias
                for index, value in enumerate(data[key].unique().sort())
            }  # fmt: skip

        self.feature_mappings = feature_mappings

        return self

    def transform(self, data: pl.DataFrame) -> pl.DataFrame:
        return data.with_columns(
            pl.col(key).replace_strict(self.feature_mappings[key])
            for key in self.feature_keys
        )  # fmt: skip

    def fit_transform(self, data: pl.DataFrame) -> pl.DataFrame:
        return self.fit(data).transform(data)

    def save_feature_mappings(self, filepath: str) -> None:
        with open(filepath, mode="wb") as file:
            pickle.dump(self.feature_mappings, file)


class ItemEncoder:
    def __init__(self, item_key: str, bias: int = 1) -> None:
        self.item_key = item_key
        self.bias = bias

    def fit(self, data: pl.DataFrame) -> ItemEncoder:
        items = data[self.item_key].unique().sort()
        item_mapping = {
            item: index + self.bias
            for index, item in enumerate(items)
        }  # fmt: skip

        self.items, self.item_mapping = items, item_mapping

        return self

    def filter_cold_items(self, data: pl.DataFrame) -> pl.DataFrame:
        return data.filter(pl.col(self.item_key).is_in(self.items))

    def save_item_mapping(self, filepath: str) -> None:
        with open(filepath, mode="wb") as file:
            pickle.dump(self.item_mapping, file)


class TimestampTransformer:
    def __init__(
        self,
        timestamp_key: str = "timestamp",
        hour_of_day_key: str = "hour_of_day",
        time_of_day_key: str = "time_of_day",
    ) -> None:
        self.timestamp_key = timestamp_key

        self.hour_of_day = pl.col(timestamp_key).dt.hour().alias(hour_of_day_key)
        self.time_of_day = (
            pl.col(hour_of_day_key)
            .cut(
                (6, 12, 18),
                labels=("NIGHT", "MORNING", "AFTERNOON", "EVENING"),
                left_closed=True,
            )
            .alias(time_of_day_key)
        )

    def __call__(self, data: pl.DataFrame) -> pl.DataFrame:
        return data.with_columns(self.hour_of_day).with_columns(self.time_of_day)
