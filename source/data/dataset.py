from __future__ import annotations

from dataclasses import dataclass
from random import randint
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


@dataclass
class SequentialDataset(Dataset):
    data: list[dict]
    user_key: str = "user_id"
    item_key: str = "item_id"
    timestamp_key: str = "timestamp"
    feature_keys: Sequence[str] = ()
    max_length: int = 64
    min_length: int = 1
    use_random_slice: bool = False

    def __post_init__(self) -> None:
        # convert sequences into numpy.ndarray to significantly improve peformance
        for example_data in tqdm(self.data, desc="Converting interaction data to NumPy"):
            for key in (self.item_key, *self.feature_keys):
                if not isinstance(example_data[key], np.ndarray):
                    dtype = np.float32 if isinstance(example_data[key][0], float) else None
                    example_data[key] = np.array(example_data[key], dtype=dtype)

    def __getitem__(self, index: int) -> dict:
        example_data = self.data[index]
        example = {
            self.user_key: example_data[self.user_key],
            "history": example_data[self.item_key],
        }

        history_slice = self._get_history_slice(len(example_data[self.item_key]))

        # add inputs
        example["inputs"] = torch.from_numpy(example_data[self.item_key][history_slice])

        # add features
        for key in self.feature_keys:
            example[f"inputs.{key}"] = torch.from_numpy(example_data[key][history_slice])

        # day of recommendation request (set by `SequentialDataModule` for predict stage)
        if "request_day" in example_data:
            example["request_day"] = example_data["request_day"]

        return example

    def __len__(self) -> int:
        return len(self.data)

    def _get_history_slice(self, length: int) -> slice:
        if length <= self.max_length:
            return slice(None)  # no truncation needed

        if self.use_random_slice:
            start = randint(0, length - self.max_length)
            return slice(start, start + self.max_length)

        return slice(-self.max_length, None)

    @classmethod
    def from_polars(
        cls,
        data: pl.DataFrame,
        user_key: str = "user_id",
        item_key: str = "item_id",
        timestamp_key: str = "timestamp",
        feature_keys: Sequence[str] = (),
        max_length: int = 64,
        min_length: int = 1,
        use_random_slice: bool = False,
    ) -> SequentialDataset:
        """Initialize new dataset from `polars.DataFrame`.

        Args:
            data (pl.DataFrame): interactions used to build dataset.
            user_key (str, optional): name of user column in data.
                Defaults to "user_id".
            item_key (str, optional): name of item column in data.
                Defaults to "item_id".
            timestamp_key (str, optional): name of timestamp column in data.
                Defaults to "timestamp".
            feature_keys (Sequence[str], optional): name of feature columns in data.
                Defaults to ().
            max_length (int, optional): maximum sequence length, longer sequences are truncated.
                Defaults to 64.
            min_length (int, optional): minimum sequence length, shorter sequences are filtered out.
                Consider setting to 2 if you plan to generate labels.
                Defaults to 1.
            use_random_slice (bool, optional): if user history exceeds max_length
                whether to use random slice instead of the most recent interactions.
                Defaults to False.

        Returns:
            SequentialDataset: sequential dataset.
        """
        data = (
            data.filter(pl.len().over(user_key) >= min_length)
            # preserve user order for reproducibility
            .group_by(user_key, maintain_order=True)
            .agg(pl.col(item_key, *feature_keys).sort_by(timestamp_key))
            .to_dicts()
        )

        return cls(
            data=data,
            user_key=user_key,
            item_key=item_key,
            timestamp_key=timestamp_key,
            feature_keys=feature_keys,
            max_length=max_length,
            min_length=min_length,
            use_random_slice=use_random_slice,
        )

    @classmethod
    def from_pandas(
        cls,
        data: pd.DataFrame,
        user_key: str = "user_id",
        item_key: str = "item_id",
        timestamp_key: str = "timestamp",
        feature_keys: Sequence[str] = (),
        max_length: int = 64,
        min_length: int = 1,
        use_random_slice: bool = False,
    ) -> SequentialDataset:
        """Initialize new dataset from `pandas.DataFrame`.

        Args:
            data (pd.DataFrame): interactions used to build dataset.
            user_key (str, optional): name of user column in data.
                Defaults to "user_id".
            item_key (str, optional): name of item column in data.
                Defaults to "item_id".
            timestamp_key (str, optional): name of timestamp column in data.
                Defaults to "timestamp".
            feature_keys (Sequence[str], optional): name of feature columns in data.
                Defaults to ().
            max_length (int, optional): maximum sequence length, longer sequences are truncated.
                Defaults to 64.
            min_length (int, optional): minimum sequence length, shorter sequences are filtered out.
                Consider setting to 2 if you plan to generate labels.
                Defaults to 1.
            use_random_slice (bool, optional): if user history exceeds max_length
                whether to use random slice instead of the most recent interactions.
                Defaults to False.

        Returns:
            SequentialDataset: sequential dataset.
        """
        data = data[data.groupby(user_key).transform("size") >= min_length]
        data = (
            data.sort_values(timestamp_key)
            .groupby(user_key, sort=True)[[item_key, *feature_keys]]
            .agg(list)
            .reset_index()
            .to_dict(orient="records")
        )

        return cls(
            data=data,
            user_key=user_key,
            item_key=item_key,
            timestamp_key=timestamp_key,
            feature_keys=feature_keys,
            max_length=max_length,
            min_length=min_length,
            use_random_slice=use_random_slice,
        )
