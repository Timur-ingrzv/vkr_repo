import comet_ml  # noqa: F401  # must be imported before torch

import logging
import os
from uuid import uuid4

import hydra
import polars as pl
import torch
from dotenv import load_dotenv
from lightning import Trainer, seed_everything
from omegaconf import DictConfig
from replay.metrics import MRR, NDCG, Coverage, HitRate, OfflineMetrics, Surprisal

from source.comet_logging import CometExperimentLogger, init_experiment, log_config
from source.data.lightning import SequentialDataModule
from source.recommender.lightning import SequentialRecommender

# load environment variables (DATA_DIR, CHECKPOINT_DIR, COMET_*) from `.env` in repo root
load_dotenv()


@hydra.main(config_path="configs/train_recommender", config_name="main", version_base=None)
def main(config: DictConfig) -> None:
    experiment = init_experiment(config)
    seed_everything(config.seed)

    # === CREATE DATA MODULE ===
    datamodule: SequentialDataModule = hydra.utils.instantiate(config.datamodule)

    # === CREATE RECOMMENDER ===
    config.model.num_items = max(datamodule.item_mapping.values()) + 1

    recommender: SequentialRecommender = hydra.utils.instantiate(config.recommender)
    recommender.init_weights()
    logging.info(f"Initialized {recommender.__class__.__name__!r}.")

    # === TRAIN RECOMMENDER ===
    run_id = experiment.get_key() if experiment is not None else uuid4().hex
    config.model_checkpoint.dirpath = os.path.join(config.checkpoint_dir, run_id)

    if experiment is not None:
        log_config(experiment, config)
        trainer: Trainer = hydra.utils.instantiate(config.trainer, logger=CometExperimentLogger(experiment))
    else:
        trainer: Trainer = hydra.utils.instantiate(config.trainer)

    trainer.fit(recommender, datamodule=datamodule)

    # === LOAD BEST MODEL CHECKPOINT ===
    recommender.load_state_dict(torch.load(trainer.checkpoint_callback.best_model_path)["state_dict"])

    # === MAKE RECOMMENDATIONS ===
    recommendations = pl.concat(trainer.predict(recommender, datamodule=datamodule))
    recommendations = datamodule.decode_items(recommendations)

    # Fix dtype
    ground_truth = datamodule.ground_truth
    dtype = ground_truth.schema[config.dataset.item_key]
    recommendations = recommendations.with_columns(
        pl.col(config.dataset.item_key).cast(ground_truth.schema[config.dataset.item_key]),
        pl.col(config.dataset.user_key).cast(ground_truth.schema[config.dataset.user_key]),
    )

    # === RUN EVALUATION ===
    metrics = {}

    evaluator = OfflineMetrics(
        [metric_cls(topk=[10, 50, 100]) for metric_cls in (Coverage, HitRate, MRR, NDCG, Surprisal)],
        query_column=config.dataset.user_key,
        item_column=config.dataset.item_key,
        rating_column="score",
    )
    metrics.update(evaluator(recommendations, ground_truth, datamodule.train_interactions))

    for name, value in metrics.items():
        print(f"{name.ljust(20)}\t{value:.3f}")

    if experiment is not None:
        experiment.log_metrics(metrics, prefix="test")
        experiment.end()


if __name__ == "__main__":
    main()
