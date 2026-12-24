import os
from argparse import Namespace
from typing import Any, Optional, Union

import comet_ml
import hydra
import torch
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from .data.lightning import SequentialDataModule
from .recommender.lightning import SequentialRecommender
from .helpers.build import build_helpers

CONFIG_ASSET_NAME = "config.yaml"


def init_experiment(config: DictConfig) -> Optional[comet_ml.Experiment]:
    rank = int(
        os.environ.get(
            "RANK",
            os.environ.get("LOCAL_RANK", "0"),
        )
    )

    if not config.enable_comet_logging or rank != 0:
        return None

    experiment = comet_ml.Experiment(
        project_name=config.project_name or os.environ.get("COMET_PROJECT_NAME"),
        workspace=os.environ.get("COMET_WORKSPACE"),
        auto_metric_logging=False,
    )

    if config.experiment_name:
        experiment.set_name(config.experiment_name)

    return experiment


def log_config(experiment: comet_ml.Experiment, config: DictConfig) -> None:
    """Log resolved config as parameters and raw config as an asset (used by `restore_experiment`)."""
    experiment.log_parameters(OmegaConf.to_container(config, resolve=True))
    experiment.log_asset_data(OmegaConf.to_yaml(config), name=CONFIG_ASSET_NAME)


class CometExperimentLogger(Logger):
    """Minimal Lightning logger that writes to an existing Comet ML experiment."""

    def __init__(self, experiment: comet_ml.Experiment) -> None:
        super().__init__()
        self._experiment = experiment

    @property
    def experiment(self) -> comet_ml.Experiment:
        return self._experiment

    @property
    def name(self) -> str:
        return self._experiment.project_name or "comet"

    @property
    def version(self) -> str:
        return self._experiment.get_key()

    @rank_zero_only
    def log_hyperparams(self, params: Union[dict[str, Any], Namespace], *args: Any, **kwargs: Any) -> None:
        if isinstance(params, Namespace):
            params = vars(params)

        self._experiment.log_parameters(params)

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        self._experiment.log_metrics(metrics, step=step)


def restore_experiment(experiment_key: str) -> tuple[SequentialDataModule, SequentialRecommender, DictConfig]:
    """Restore data module, recommender (with best checkpoint) and config from Comet ML experiment."""
    api_experiment = comet_ml.API().get_experiment_by_key(experiment_key)

    asset_id = next(
        asset["assetId"] for asset in api_experiment.get_asset_list() if asset["fileName"] == CONFIG_ASSET_NAME
    )
    config = OmegaConf.create(api_experiment.get_asset(asset_id, return_type="text"))

    datamodule: SequentialDataModule = hydra.utils.instantiate(
        config.datamodule, day_key=config.dataset.get("day_key")
    )

    # === CREATE RECOMMENDER ===
    config.model.num_items = max(datamodule.item_mapping.values()) + 1

    # Older assets stored the DecayPop weight on the recommender.
    recommender_config = config.recommender
    legacy_weight = recommender_config.pop("pop_weight", None)
    if legacy_weight is not None and config.get("decay_pop"):
        config.decay_pop.weight = legacy_weight
    recommender: SequentialRecommender = hydra.utils.instantiate(recommender_config)
    recommender.helpers.extend(build_helpers(datamodule, config))

    # === LOAD CHECKPOINT ===
    ckpt_path = os.path.join(config.checkpoint_dir, experiment_key)
    ckpt_name = os.listdir(ckpt_path)[0]

    state_dict = torch.load(os.path.join(ckpt_path, ckpt_name))["state_dict"]
    recommender.load_state_dict(state_dict)

    return datamodule, recommender, config
