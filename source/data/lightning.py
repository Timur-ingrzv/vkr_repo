import logging
import os
import pickle
from functools import cached_property
from typing import Literal, Optional, Sequence

import polars as pl
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from .collator import DataCollatorForCausalModeling, DataCollatorForMaskedModeling
from .dataset import SequentialDataset
from .sampler import RandomSampler


class SequentialDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        file_ext: str = "parquet",
        modeling_mode: Literal["causal", "masked", "random-bias"] = "causal",
        enable_negative_sampling: bool = True,
        sampling_num_negatives: int = 1,
        sampling_alpha: float = 0.0,
        user_key: str = "user_id",
        item_key: str = "item_id",
        timestamp_key: str = "timestamp",
        feature_keys: Sequence[str] = (),
        day_key: Optional[str] = None,
        max_length: int = 64,
        batch_size: int = 128,
        num_workers: int = 16,
        mask_token_id: int = 1,
        masking_p: float = 0.2,
    ) -> None:
        super().__init__()

        self.data_dir = data_dir
        self.file_ext = file_ext

        self.enable_negative_sampling = enable_negative_sampling
        self.sampling_num_negatives = sampling_num_negatives
        self.sampling_alpha = sampling_alpha

        if enable_negative_sampling:
            logging.info(
                f"negative sampling is enabled with {sampling_num_negatives!r} negative samples per batch "
                f"and smoothing factor {sampling_alpha!r}."
            )
        else:
            logging.info("negative sampling is disabled.")

        self.modeling_mode = modeling_mode
        logging.info(f"set modeling mode to {modeling_mode!r}.")

        # day column is passed as one more feature: batch gets `inputs.{day_key}` and `labels.{day_key}`
        # (day of each label), it is not embedded unless listed in `feature_keys`
        self.day_key = day_key
        if day_key is not None:
            feature_keys = (*feature_keys, day_key)

        self.collator_params = dict(feature_keys=feature_keys)

        if modeling_mode == "causal":
            self.collator_cls = DataCollatorForCausalModeling
        elif modeling_mode == "masked":
            self.collator_cls = DataCollatorForMaskedModeling

            self.mask_token_id = mask_token_id
            self.masking_p = masking_p

            self.collator_params.update(dict(mask_token_id=mask_token_id, masking_p=masking_p))

        self.user_key = user_key
        self.item_key = item_key
        self.timestamp_key = timestamp_key
        self.feature_keys = feature_keys
        self.max_length = max_length

        self.dataset_params = dict(
            user_key=user_key,
            item_key=item_key,
            timestamp_key=timestamp_key,
            feature_keys=feature_keys,
            max_length=max_length,
        )

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.dataloader_params = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )

    def split_helper_train(self, days: int) -> pl.DataFrame:
        """Reserve the initial calendar window before fitting the model and sampler."""
        if not self.day_key or days <= 0:
            raise ValueError("Helper split requires a day column and a positive number of days")
        train = self.train_interactions
        first = train[self.day_key].min()
        if first is None or train[self.day_key].null_count():
            raise ValueError("Helper split requires nonempty training data with valid day indices")
        boundary = first + days
        remaining = train.filter(pl.col(self.day_key) >= boundary)
        if remaining.is_empty() or not remaining[self.user_key].is_duplicated().any():
            raise ValueError(f"No train sequences of length >= 2 remain after reserving {days} days")
        self.train_interactions = remaining
        return train.filter(pl.col(self.day_key) < boundary)

    def setup(self, stage: str) -> None:
        if stage == "fit":
            train_interactions = self.encode_items(self.train_interactions)

            if self.enable_negative_sampling:
                self.sampler = RandomSampler.from_polars(
                    train_interactions,
                    item_key=self.item_key,
                    alpha=self.sampling_alpha,
                    num_neg_samples=self.sampling_num_negatives,
                )
            else:
                self.sampler = None

            self.train_dataset = SequentialDataset.from_polars(
                train_interactions,
                min_length=2,
                use_random_slice=True,
                **self.dataset_params,
            )
            self.val_dataset = SequentialDataset.from_polars(
                self.encode_items(self.val_interactions),
                min_length=2,
                **self.dataset_params,
            )
        elif stage == "predict":
            self.test_dataset = SequentialDataset.from_polars(
                self.encode_items(self.test_interactions),
                **self.dataset_params,
            )

            # recommendation is requested on the day of ground truth interaction
            if self.day_key is not None:
                request_days = dict(self.ground_truth.select(self.user_key, self.day_key).iter_rows())

                for example_data in self.test_dataset.data:
                    example_data["request_day"] = request_days[example_data[self.user_key]]

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            collate_fn=self.collator_cls("train", sampler=self.sampler, **self.collator_params),
            **self.dataloader_params,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            collate_fn=self.collator_cls("eval", **self.collator_params),
            **self.dataloader_params,
        )

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            collate_fn=self.collator_cls("predict", **self.collator_params),
            **self.dataloader_params,
        )

    def load_data(self, subset: str) -> pl.DataFrame:
        filepath = os.path.join(self.data_dir, f"{subset}.{self.file_ext}")

        if self.file_ext == "csv":
            return pl.read_csv(filepath)
        elif self.file_ext == "parquet":
            return pl.read_parquet(filepath)
        else:
            raise ValueError(f"File extension {self.file_ext!r} is not supported.")

    @cached_property
    def train_interactions(self) -> pl.DataFrame:
        return self.load_data("train_interactions")

    @cached_property
    def val_interactions(self) -> pl.DataFrame:
        return self.load_data("val_interactions")

    @cached_property
    def test_interactions(self) -> pl.DataFrame:
        return self.load_data("test_interactions")

    @cached_property
    def ground_truth(self) -> pl.DataFrame:
        return self.load_data("ground_truth")

    @cached_property
    def item_mapping(self) -> dict:
        with open(os.path.join(self.data_dir, "item_mapping.pkl"), mode="rb") as file:
            item_mapping = pickle.load(file)

        if self.modeling_mode == "masked":
            # increment index by 1 to avoid collision with `mask_token_id`
            item_mapping = {item: index + 1 for item, index in item_mapping.items()}

        return item_mapping

    @cached_property
    def inverse_item_mapping(self) -> dict:
        return {index: item for item, index in self.item_mapping.items()}

    def encode_items(self, interactions: pl.DataFrame) -> pl.DataFrame:
        return interactions.with_columns(pl.col(self.item_key).replace_strict(self.item_mapping))

    def decode_items(self, interactions: pl.DataFrame) -> pl.DataFrame:
        return interactions.with_columns(pl.col(self.item_key).replace_strict(self.inverse_item_mapping))
