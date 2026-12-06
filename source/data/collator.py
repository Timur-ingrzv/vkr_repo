from functools import partial
from typing import Literal, Optional, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from .sampler import Sampler


class DataCollator:
    def __init__(
        self,
        stage: Literal["train", "eval", "predict"],
        pad_token_id: int = 0,
        pad_side: Literal["left", "right"] = "left",
        sampler: Optional[Sampler] = None,
        feature_keys: Sequence[str] = (),
    ) -> None:
        self.stage = stage
        self.pad_token_id = pad_token_id
        self.pad_side = pad_side
        self.sampler = sampler
        self.feature_keys = feature_keys

        self.pad_sequence = partial(pad_sequence, batch_first=True, padding_side=pad_side)

    def __call__(self, examples: list[dict]) -> dict:
        batch = {key: [example[key] for example in examples] for key in examples[0].keys()}

        # collate inputs
        batch["inputs"] = self.pad_sequence(batch["inputs"], padding_value=self.pad_token_id)

        # add labels if necessary
        if self.stage == "train":
            batch["labels"] = batch["inputs"].where(batch["inputs"] != self.pad_token_id, -100)
        elif self.stage == "eval":
            batch["labels"] = batch["inputs"][:, -1].clone()

            # truncate history
            batch["history"] = [history[:-1] for history in batch["history"]]

        # collate feature inputs
        for key in self.feature_keys:
            batch[f"inputs.{key}"] = self.pad_sequence(batch[f"inputs.{key}"])

            # add feature labels if necessary
            if self.stage == "train":
                batch[f"labels.{key}"] = batch[f"inputs.{key}"].clone()
            elif self.stage == "eval":
                batch[f"labels.{key}"] = batch[f"inputs.{key}"][:, -1].clone()

        batch = self._post_process_batch(batch)

        # day of recommendation request (predict stage) -> LongTensor (B,)
        if "request_day" in batch:
            batch["request_day"] = torch.tensor(batch["request_day"])

        # add padding mask
        batch["padding_mask"] = batch["inputs"] == self.pad_token_id

        # add per-batch negative samples if necessary
        if self.sampler is not None:
            batch["neg_samples"] = self.sampler()

        return batch

    def _post_process_batch(self, batch: dict) -> dict:
        return batch


class DataCollatorForCausalModeling(DataCollator):
    def __init__(
        self,
        stage: Literal["train", "eval", "predict"],
        pad_token_id: int = 0,
        pad_side: Literal["left", "right"] = "left",
        sampler: Optional[Sampler] = None,
        feature_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(stage, pad_token_id, pad_side, sampler, feature_keys)

    def _post_process_batch(self, batch: dict) -> dict:
        if self.stage == "train":
            batch["inputs"] = batch["inputs"][:, :-1]
            batch["labels"] = batch["labels"][:, 1:]

            for key in self.feature_keys:
                batch[f"inputs.{key}"] = batch[f"inputs.{key}"][:, :-1]
                batch[f"labels.{key}"] = batch[f"labels.{key}"][:, 1:]
        elif self.stage == "eval":
            batch["inputs"] = batch["inputs"][:, :-1]

            for key in self.feature_keys:
                batch[f"inputs.{key}"] = batch[f"inputs.{key}"][:, :-1]

        return batch


class DataCollatorForMaskedModeling(DataCollator):
    def __init__(
        self,
        stage: Literal["train", "eval", "predict"],
        mask_token_id: int = 1,
        masking_p: float = 0.1,
        pad_token_id: int = 0,
        pad_side: Literal["left", "right"] = "left",
        sampler: Optional[Sampler] = None,
        feature_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(stage, pad_token_id, pad_side, sampler, feature_keys)

        self.mask_token_id = mask_token_id
        self.masking_p = masking_p

    def _post_process_batch(self, batch: dict) -> dict:
        if self.stage == "train":
            # apply random masking
            mask = torch.rand_like(batch["inputs"], dtype=torch.float32) < self.masking_p

            # do not mask padding tokens
            mask = mask & (batch["inputs"] != self.pad_token_id)

            batch["inputs"].masked_fill_(mask, self.mask_token_id)
            batch["labels"].masked_fill_(~mask, -100)
        elif self.stage == "eval":
            # mask last token only
            batch["inputs"][:, -1] = self.mask_token_id
        else:
            # add mask token to the end of sequence
            inputs = torch.empty_like(batch["inputs"])

            inputs[:, :-1] = batch["inputs"][:, 1:]
            inputs[:, -1] = self.mask_token_id

            batch["inputs"] = inputs

        return batch
