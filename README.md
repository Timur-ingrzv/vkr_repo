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
