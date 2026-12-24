import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig

from source.data.lightning import SequentialDataModule
from . import BaseHelper, DecayPop, MarkovChain, SANSA


def build_decay_pop(datamodule: SequentialDataModule, config: DictConfig) -> DecayPop:
    """Log decay popularity table `(num_days, num_items)` for popularity prior in logits.

    Daily shares are estimated on all observed histories (train + val + test, without ground truth),
    row `d` uses only days `[d - window_days, d)`, so the target day is never seen.
    """
    item, day = config.dataset.item_key, config.dataset.day_key

    interactions = datamodule.encode_items(
        pl.concat(
            [
                datamodule.train_interactions.select(item, day),
                datamodule.val_interactions.select(item, day),
                datamodule.test_interactions.select(item, day)
            ]
        )
    ).unique()
    num_days = max(interactions[day].max(), datamodule.ground_truth[day].max()) + 1

    helper = DecayPop(
        item_key=item,
        day_key=day,
        weight=config.decay_pop.weight,
        beta=config.decay_pop.beta,
        window_days=config.decay_pop.window_days,
    ).fit(interactions, num_items=config.model.num_items)
    helper.log_pop = torch.from_numpy(np.log(helper.daily_table(num_days) + config.decay_pop.eps))
    return helper


def build_helpers(datamodule: SequentialDataModule, config: DictConfig) -> list[BaseHelper]:
    helpers = []
    # Build the daily prior on the original histories before reserving the helper window.
    if config.get("decay_pop") and config.decay_pop.enabled:
        helpers.append(build_decay_pop(datamodule, config))
    if config.get("markov_chain") and config.markov_chain.enabled:
        helpers.append(MarkovChain(
            user_key=datamodule.user_key,
            item_key=datamodule.item_key,
            timestamp_key=datamodule.timestamp_key,
            mask_token_id=getattr(datamodule, "mask_token_id", None),
            weight=config.markov_chain.weight,
            alpha=config.markov_chain.alpha,
            max_time_gap=config.markov_chain.max_time_gap,
        ))

    if config.get("sansa") and config.sansa.enabled:
        if datamodule.modeling_mode != "causal":
            raise ValueError("SANSA only supports causal SASRec batches")
        options = {key: value for key, value in config.sansa.items() if key != "enabled"}
        helpers.append(SANSA(user_key=datamodule.user_key, item_key=datamodule.item_key, **options))

    trainable = [helper for helper in helpers if helper.requires_training]
    if trainable:
        interactions = datamodule.split_helper_train(config.helper_split.days)
        encoded = datamodule.encode_items(interactions)
        for helper in trainable:
            helper.fit(encoded, config.model.num_items)
    return helpers
