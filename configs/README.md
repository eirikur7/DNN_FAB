# Config files

Two files control a run:

- `data.yaml`: which data to use and how to split it.
- `dnn.yaml`: the networks, the search and which models to keep.

Run with other files using `python main.py --data <file> --dnn <file>`.

---

## data.yaml

| Setting | Required | Meaning |
|---|---|---|
| `path` | yes | Path to the CSV file, relative to the project folder. |
| `inputs` | yes | List of columns the network gets as input. |
| `outputs` | yes | List of columns the network should predict. One or more. |
| `split` | no | How to divide the rows (see below). Defaults are used for anything left out. |
| `split_column` | no | Choose the set of each row yourself (see below). |
| `cross_validation` | no | Use cross-validation instead of one validation set (see below). |

All input and output columns must contain numbers. Rows with an empty cell in one of these columns are removed.

### split

| Setting | Default | Meaning |
|---|---|---|
| `train` | 0.70 | Share of rows the networks learn from. |
| `validation` | 0.15 | Share of rows used to compare networks and to stop training when they stop improving. |
| `test` | 0.15 | Share of rows kept aside until the end, for an honest final score of the kept models. |
| `seed` | 42 | Random seed for the split. The same seed gives the same split every run. |

`train + validation + test` must add up to 1.

The split ratios are a choice, not something to optimise: changing them changes where the score is measured, not how good the networks are.

### split_column

Set `split_column: <column name>` to decide yourself which rows go where. That column must contain `train`, `validation` or `test` in every row, and each set needs at least one row. The `split` ratios are then ignored.

### cross_validation

For small datasets, where a single validation set has too few rows to compare networks reliably.

```yaml
cross_validation:
  folds: 5
  group_columns: [series, step]
```

| Setting | Required | Meaning |
|---|---|---|
| `folds` | yes | Into how many parts (folds) the train + validation rows are divided. At least 2. |
| `group_columns` | no | Rows with the same values in these columns always stay in the same fold. |

How it works:

1. The train and validation rows are put together and divided into folds. The test rows stay aside.
2. Each trial trains one network per fold. Each time a different fold is the validation set, and the other folds are trained on.
3. The trial's score is the average over the folds, so every trial is judged on all train + validation rows.
4. The model the trial keeps is trained on all train + validation rows, for the average number of epochs the folds needed (there are no validation rows left for early stopping).

Use `group_columns` when several rows belong together, for example several measurements of one sample. If they were spread over different folds, a network would be validated on a sample it already saw during training, and its score would look better than it really is.

Each trial takes about `folds + 1` times as long as without cross-validation.

---

## dnn.yaml

| Setting | Meaning |
|---|---|
| `run_name` | Name of the run. Results go to `results/<run_name>_<date_time>/`. |
| `start` | Hyperparameters of the first trial (see below). |
| `search` | How long to search and what to try. |
| `training` | How each network is trained. |
| `keep_models` | Which model files to keep after the search. |

### Hyperparameters

Hyperparameters are the settings chosen before training. They decide how well a network can learn.

| Hyperparameter | Meaning |
|---|---|
| `layers` | Neurons in each hidden layer. `[64, 64]` is two layers of 64 neurons. More and wider layers can learn more complex patterns, but train slower and overfit more easily. |
| `activation` | The function each neuron applies to its output. It lets the network learn curved (non-linear) relations. Common: `relu`, `tanh`, `gelu`. |
| `learning_rate` | How big a step the network takes each time it adjusts its weights. Too big: it jumps around and never settles. Too small: it learns very slowly. |
| `batch_size` | How many rows the network looks at before each adjustment. Smaller batches give noisier but often better learning; larger batches are faster. |
| `dropout` | Share of neurons randomly switched off during training (0 to 1). Helps against overfitting: memorising the training rows instead of learning the pattern. |

### start

The hyperparameters of trial 0: your best guess. It is the baseline the search has to beat.

```yaml
start:
  layers: [64, 64]
  activation: relu
  learning_rate: 0.001
  batch_size: 32
  dropout: 0.0
```

### search

| Setting | Meaning |
|---|---|
| `n_trials` | How many networks the search trains, after the start trial. |
| `timeout_minutes` | Stop after this many minutes, even if not all trials are done. `null` means no time limit. |
| `metric` | The validation score that guides the search: `mae`, `rmse` or `mae_rmse` (see Scores). |
| `space` | What the search may try for each hyperparameter. |

In `space`, each hyperparameter is either a range or a list of choices:

```yaml
n_layers: {min: 1, max: 4}                           # any whole number from 1 to 4
learning_rate: {min: 0.0001, max: 0.01, log: true}   # any value in the range
activation: [relu, tanh, gelu]                       # one of these choices
```

- Whole numbers for `min` and `max` give whole numbers; decimals give decimals.
- `log: true` tries small and large values equally often. Use it for ranges that span several powers of ten, like the learning rate.

The space needs all of: `n_layers`, `units` (neurons per layer, the same for every layer), `activation`, `learning_rate`, `batch_size`, `dropout`.

### training

| Setting | Meaning |
|---|---|
| `max_epochs` | Most epochs a network may train. An epoch is one pass through all training rows. |
| `patience` | Stop training when the validation loss has not improved for this many epochs, and go back to the best epoch (early stopping). |
| `loss` | What the network minimises while learning: `mse` (mean squared error), `mae` (mean absolute error) or `huber` (a mix: like mse for small errors, like mae for big ones). |

### keep_models

Every trial saves its model file. After the search, this decides which files stay. The scores of all trials are saved either way.

```yaml
keep_models:
  mode: best_n
  scores:
    mae: 3
    rmse: 5
    mae_rmse: 5
```

| Mode | Meaning of the number per score |
|---|---|
| `best_n` | Keep the N best trials by that score. |
| `within_percent` | Keep every trial within X% of the best value of that score. |
| `all` | Keep every model file. The scores are not used. |

A model that qualifies for several scores is kept once.

---

## Scores

Measured on the validation set during the search, in scaled units so every output counts equally. Lower is better.

| Score | Meaning |
|---|---|
| `mae` | Mean absolute error: the average size of the error. Every error counts equally. |
| `rmse` | Root mean squared error: like mae, but big errors count much more. |
| `mae_rmse` | `(mae + rmse) / 2`: a balance of the two. |

R² (the share of the variation the model explains; 1 is perfect) is also saved for every trial, but it is not used to keep models: on the same data it ranks models almost exactly like rmse.

The test scores of the kept models are given per output, in real units.
