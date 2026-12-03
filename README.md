# README

### Installation

Before getting started, you should install the required dependencies:

```bash
uv pip install -r requirements.txt
```

and set up environment variables. Copy the template and fill in the values:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `DATA_DIR` | Path to the data directory. Must contain subfolders, each representing a separate dataset (e.g. `zvuk-large/`, produced by `notebooks/process_zvuk.ipynb`). |
| `CHECKPOINT_DIR` | Path where model checkpoints are saved. |
| `COMET_API_KEY` | Comet ML API key (required only when Comet logging is enabled). |
| `COMET_WORKSPACE` | Comet ML workspace. |
| `COMET_PROJECT_NAME` | Fallback project name if `project_name` in the config is empty. |

`.env` is loaded automatically by the training script. Alternatively, export the variables in your shell.

Add a config file for every dataset in `scripts/configs/train_recommender/dataset/`. Use `zvuk-large.yaml` as a reference.

---

### Usage

To run an experiment with default settings, use:

```bash
python -m scripts.train_recommender
```

Experiments are configured via [Hydra](https://hydra.cc/). The main configuration file is located in `scripts/configs/train_recommender/main.yaml`. Parameters can be easily overridden from the command line, e.g.:

```bash
python -m scripts.train_recommender -m seed=42,451,1985 model=BERT4Rec sampling_num_negatives=100
```

### Logging

Experiments are tracked with [Comet ML](https://www.comet.com/). Enable logging with:

```bash
python -m scripts.train_recommender enable_comet_logging=true experiment_name=sasrec-baseline
```

Training/validation metrics, the config (as parameters and as `config.yaml` asset) and final test metrics (`test_*`) are logged. Checkpoints are saved to `$CHECKPOINT_DIR/<experiment_key>/`. A trained run can be restored with `source.comet_logging.restore_experiment(experiment_key)`.
