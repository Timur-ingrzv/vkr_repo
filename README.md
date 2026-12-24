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
| `CHECKPOINT_DIR` | Root for local runs, TensorBoard archives and checkpoints. Defaults to `./checkpoints`. |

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

### TensorBoard and Kaggle downloads

Lightning logs locally on every run. Example from the repository root in Kaggle:

```python
!{PYTHON} -m scripts.train_recommender experiment_name=sasrec-sansa data_dir=data_yambda checkpoint_dir=/kaggle/working/runs sansa.enabled=true datamodule.batch_size=64 trainer.devices=[0,1]
```

Each run has a unique directory under `/kaggle/working/runs/vkr-project/`.
After test evaluation, download the adjacent ZIP from Kaggle Output. It contains
TensorBoard events, the resolved `config.yaml`, `hparams.yaml` and `test_metrics.json`.
The best checkpoint stays in the run's `checkpoints/` directory and can be downloaded
separately. If a job stops early, the event files already written can still be opened.

Extract one or more run archives into the same local directory and start TensorBoard.

```bash
python -m pip install tensorboard==2.20.0
unzip 'sasrec-sansa-*.zip' -d runs
tensorboard --logdir runs
```

Open [localhost:6006](http://localhost:6006) to compare training loss, learning rate,
validation metrics and final `test/` scores. For short runs use `trainer.log_every_n_steps=1`.

To restore a trusted local model, place its best checkpoint under
`<run_dir>/checkpoints/` and call
`source.tensorboard_logging.restore_experiment(run_dir, data_dir=dataset_path)`.
The original dataset is required to rebuild helper weights.

### Markov transitions

Run with a first-order transition prior on its own or together with DecayPop.

```bash
python -m scripts.train_recommender markov_chain.enabled=true
python -m scripts.train_recommender markov_chain.enabled=true markov_chain.weight=0.5 decay_pop.enabled=true
```

When a helper requires training, the first `helper_split.days` calendar days (default 30)
of the training file are reserved for helpers. The model and negative sampler use the
remaining training events. Validation, test histories and the item mapping stay intact.
Baseline and DecayPop-only runs use the entire training file. Account for this difference
when comparing experiments.

MarkovChain counts consecutive events per user, including repeats, with a gap of at
most `markov_chain.max_time_gap` seconds (default 1800). Timestamps must be in seconds.
Each candidate receives `weight * log1p(count / alpha)` during training and ranking.
Unseen transitions contribute zero. For masked training the immediately preceding
token must be visible. Ranking uses the last observed item.

Transition buffers are rebuilt on each run. To load a checkpoint in a separate process,
build the helpers again from the same data and configuration before prediction.

### SANSA for SASRec

Install the optional dependencies with `python -m pip install -r requirements-sansa.txt`.
The [official SANSA package](https://github.com/glami/sansa) depends on scikit-sparse,
which needs SuiteSparse development headers when built from source.

```bash
python -m scripts.train_recommender sansa.enabled=true
python -m scripts.train_recommender sansa.enabled=true markov_chain.enabled=true decay_pop.enabled=true
```

SANSA and MarkovChain share the same initial training window. Each run fits ICF on
binary user–item pairs in that window. The CPU computes the sparse product
`W1 @ W2 + I` once for active tracks. Adding the identity compensates for the
negative self-contribution in SANSA's raw forward pass. Unseen tracks score zero.

During training, each position uses the last `sansa.context_length` inputs (default 20)
up to and including that position. Ranking uses the same window at the end of the
observed history. Each distinct track contributes one row of the product, scaled by
`sansa.weight`. Previously heard candidates remain eligible.

The configured density controls the factors. The product may be much denser.
Monitor peak CPU memory during fitting and the logged CSR size before GPU training.
If it exceeds the budget, reduce `sansa.weight_matrix_density` and refit.
