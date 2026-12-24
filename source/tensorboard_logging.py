import json
import logging
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import hydra
import torch
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from .data.lightning import SequentialDataModule
from .helpers.build import build_helpers
from .recommender.lightning import SequentialRecommender


def configure_run(config: DictConfig) -> TensorBoardLogger:
    """Give Lightning's DDP subprocesses the same run and checkpoint directories."""
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    if rank == 0:
        os.environ["RECSYS_RUN_ID"] = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    run_id = os.environ["RECSYS_RUN_ID"]
    name = config.experiment_name or config.model._target_.split(".")[-1]
    logger = TensorBoardLogger(
        save_dir=str(Path(config.checkpoint_dir).resolve()),
        name=config.project_name,
        version=f"{name}-{run_id}",
        default_hp_metric=False,
    )
    root = Path(logger.log_dir)
    config.model_checkpoint.dirpath = str(root / "checkpoints")
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(config, root / "config.yaml", resolve=True)
        logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))
        logger.experiment.add_text("configuration", "```yaml\n" + OmegaConf.to_yaml(config, resolve=True) + "```")
        logger.save()
        logging.info("TensorBoard run: %s", root)
    return logger


def export_run(logger: TensorBoardLogger, metrics: dict, step: int) -> Path:
    """Flush test scalars and package portable logs without model weights or input data."""
    root = Path(logger.log_dir)
    scores = {name: float(value) for name, value in metrics.items()}
    logger.log_metrics({f"test/{name}": value for name, value in scores.items()}, step=step)
    logger.finalize("success")
    (root / "test_metrics.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    archive = root.parent / f"{root.name}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for path in [*root.glob("events.out.tfevents.*"), root / "config.yaml",
                     root / "hparams.yaml", root / "test_metrics.json"]:
            output.write(path, f"{root.name}/{path.name}")
    return archive


def restore_experiment(
    run_dir: str | Path, data_dir: str | None = None,
) -> tuple[SequentialDataModule, SequentialRecommender, DictConfig]:
    """Restore a local run with its original dataset and best checkpoint."""
    root = Path(run_dir)
    config = OmegaConf.load(root / "config.yaml")
    if data_dir is not None:
        config.data_dir = config.datamodule.data_dir = data_dir
    config.model_checkpoint.dirpath = str(root / "checkpoints")
    checkpoints = list((root / "checkpoints").glob("*.ckpt"))
    if len(checkpoints) != 1:
        raise ValueError(f"Expected one best checkpoint in {root / 'checkpoints'}, found {len(checkpoints)}")
    datamodule = hydra.utils.instantiate(config.datamodule, day_key=config.dataset.day_key)
    recommender = hydra.utils.instantiate(config.recommender)
    recommender.helpers.extend(build_helpers(datamodule, config))
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
    recommender.load_state_dict(checkpoint["state_dict"])
    return datamodule, recommender, config
