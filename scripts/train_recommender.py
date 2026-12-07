import comet_ml  # noqa: F401  # must be imported before torch

import logging
import os
from uuid import uuid4

import hydra
import numpy as np
import polars as pl
import torch
from dotenv import load_dotenv
from lightning import Trainer, seed_everything
from omegaconf import DictConfig
from replay.metrics import MRR, NDCG, Coverage, HitRate, OfflineMetrics, Surprisal

from source.comet_logging import CometExperimentLogger, init_experiment, log_config
from source.data.lightning import SequentialDataModule
from source.helpers import DecayPop
from source.recommender.lightning import SequentialRecommender
from lightning.pytorch.callbacks import BasePredictionWriter
from lightning.pytorch.loggers.logger import DummyLogger

# load environment variables (DATA_DIR, CHECKPOINT_DIR, COMET_*) from `.env` in repo root
load_dotenv()

class DistributedPredictionWriter(BasePredictionWriter):
    def __init__(self) -> None:
        super().__init__(write_interval="epoch")

        self.recommendations = None

    def write_on_epoch_end(
        self,
        trainer,
        pl_module,
        predictions,
        batch_indices,
    ) -> None:

        output_dir = os.path.join(
            trainer.checkpoint_callback.dirpath,
            "predictions",
        )

        os.makedirs(output_dir, exist_ok=True)

        rank = trainer.global_rank

        recommendations = pl.concat(predictions)

        recommendations.write_parquet(
            os.path.join(output_dir, f"rank_{rank}.parquet")
        )

        trainer.strategy.barrier()

        if trainer.is_global_zero:
            self.recommendations = pl.concat([
                pl.read_parquet(
                    os.path.join(output_dir, f"rank_{i}.parquet")
                )
                for i in range(trainer.world_size)
            ])

            for i in range(trainer.world_size):
                os.remove(
                    os.path.join(output_dir, f"rank_{i}.parquet")
                )

            os.rmdir(output_dir)

def build_log_pop(datamodule: SequentialDataModule, config: DictConfig) -> torch.Tensor:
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
        beta=config.decay_pop.beta,
        window_days=config.decay_pop.window_days,
    ).fit(interactions, num_items=config.model.num_items)
    return torch.from_numpy(np.log(helper.daily_table(num_days) + config.decay_pop.eps))


@hydra.main(
    config_path="configs/train_recommender",
    config_name="main",
    version_base=None,
)
def main(config: DictConfig) -> None:
    experiment = init_experiment(config)

    seed_everything(config.seed)

    # === CREATE DATA MODULE ===
    datamodule: SequentialDataModule = hydra.utils.instantiate(
        config.datamodule,
        day_key=config.dataset.day_key,
    )

    # === CREATE RECOMMENDER ===
    config.model.num_items = max(
        datamodule.item_mapping.values()
    ) + 1

    recommender: SequentialRecommender = hydra.utils.instantiate(
        config.recommender
    )

    recommender.init_weights()

    if config.decay_pop.enabled:
        recommender.set_log_pop(
            build_log_pop(datamodule, config)
        )

        logging.info(
            "[DecayPop] Enabled decay popularity prior in logits."
        )

    logging.info(
        f"Initialized {recommender.__class__.__name__!r}."
    )

    # === CONFIGURE CHECKPOINTS ===
    run_id = (
        experiment.get_key()
        if experiment is not None
        else uuid4().hex
    )

    config.model_checkpoint.dirpath = os.path.join(
        config.checkpoint_dir,
        run_id,
    )

    # === CONFIGURE LOGGER ===
    logger = (
        CometExperimentLogger(experiment)
        if experiment is not None
        else DummyLogger()
    )

    trainer_factory = hydra.utils.instantiate(
        config.trainer,
        _partial_=True,
    )

    if experiment is not None:
        log_config(experiment, config)

    # === CREATE TRAINER ===
    trainer: Trainer = trainer_factory(logger=logger)

    prediction_writer = DistributedPredictionWriter()

    trainer.callbacks.append(prediction_writer)

    # === TRAIN RECOMMENDER ===
    trainer.fit(
        recommender,
        datamodule=datamodule,
    )

    # === MAKE DISTRIBUTED RECOMMENDATIONS ===
    trainer.predict(
        recommender,
        datamodule=datamodule,
        ckpt_path="best",
        return_predictions=False,
    )

    # === EVALUATE ONLY ON RANK 0 ===
    if not trainer.is_global_zero:
        return

    recommendations = prediction_writer.recommendations

    recommendations = datamodule.decode_items(
        recommendations
    )

    # === FIX DTYPE ===
    ground_truth = datamodule.ground_truth

    recommendations = recommendations.with_columns(
        pl.col(config.dataset.item_key).cast(
            ground_truth.schema[config.dataset.item_key]
        ),
        pl.col(config.dataset.user_key).cast(
            ground_truth.schema[config.dataset.user_key]
        ),
    )

    # === RUN EVALUATION ===
    evaluator = OfflineMetrics(
        [
            metric_cls(topk=[10, 50, 100])
            for metric_cls in (
                Coverage,
                HitRate,
                MRR,
                NDCG,
                Surprisal,
            )
        ],
        query_column=config.dataset.user_key,
        item_column=config.dataset.item_key,
        rating_column="score",
    )

    metrics = evaluator(
        recommendations,
        ground_truth,
        datamodule.train_interactions,
    )

    for name, value in metrics.items():
        print(f"{name.ljust(20)}\t{value:.3f}")

    # === LOG TEST METRICS ===
    if experiment is not None:
        experiment.log_metrics(
            metrics,
            prefix="test",
            step=trainer.global_step,
        )

        experiment.end()


if __name__ == "__main__":
    main()