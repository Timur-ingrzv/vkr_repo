import logging
import os

import hydra
import polars as pl
from dotenv import load_dotenv
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import BasePredictionWriter
from omegaconf import DictConfig
from replay.metrics import MRR, NDCG, Coverage, HitRate, OfflineMetrics, Surprisal
from IPython.display import clear_output
from source.tensorboard_logging import configure_run, export_run, process_rank
from source.data.lightning import SequentialDataModule
from source.helpers.build import build_helpers
from source.recommender.lightning import SequentialRecommender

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


@hydra.main(
    config_path="configs/train_recommender",
    config_name="main",
    version_base=None,
)
def main(config: DictConfig) -> None:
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

    recommender.helpers.extend(build_helpers(datamodule, config))

    logging.info(
        f"Initialized {recommender.__class__.__name__!r}."
    )

    logger = configure_run(config)
    trainer_factory = hydra.utils.instantiate(
        config.trainer,
        _partial_=True,
    )

    # === CREATE TRAINER ===
    trainer: Trainer = trainer_factory(logger=logger)

    prediction_writer = DistributedPredictionWriter()

    trainer.callbacks.append(prediction_writer)

    # === TRAIN RECOMMENDER ===
    trainer.fit(
        recommender,
        datamodule=datamodule,
    )

    final_step = trainer.global_step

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
    clear_output(wait=True)
    print(f"Evaluation metrics for {config.experiment_name}:")
    for name, value in metrics.items():
        print(f"{name.ljust(20)}\t{value:.3f}")
    with open(f'metrics/test_metrics_{config.experiment_name}.json', 'w') as f:
        import json
        json.dump(metrics, f, indent=2)
    archive = export_run(logger, metrics, final_step)
    logging.info("TensorBoard archive: %s", archive)
    logging.info("Best checkpoint: %s", trainer.checkpoint_callback.best_model_path)


if __name__ == "__main__":
    if process_rank() != 0:
        logging.disable(logging.CRITICAL)
    main()
