# DNN maker

Train many neural networks on a CSV dataset, search for the best hyperparameters, and keep the best models.

You describe your data and the search in two YAML files. The program trains a network for every trial, scores each one, keeps the best model files, and saves the scores of every trial for analysis.

## Setup

```
conda create -n dnn_maker python=3.12
conda activate dnn_maker
pip install -r requirements.txt
```

## Usage

1. Put your CSV in `data/`.
2. Fill in `configs/data.yaml`: the CSV path, the input columns and the output columns.
3. Fill in `configs/dnn.yaml`: the run name, the starting hyperparameters, the search space and the search time.
4. Run:

```
python main.py
```

To use other config files:

```
python main.py --data configs/my_data.yaml --dnn configs/my_dnn.yaml
```

`configs/README.md` explains every setting.

## What the program does

1. Loads the configs and creates a new folder in `results/`.
2. Loads the CSV and keeps the input and output columns.
3. Divides the rows into train, validation and test sets (or, with cross-validation, into folds plus a test set).
4. Scales every column to a similar range (fitted on the training rows only).
5. Trains the start trial, then lets Optuna search: each trial is a network with different hyperparameters, scored on the validation set.
6. Keeps the model files of the best trials and deletes the rest.
7. Scores the kept models on the test set.
8. Saves the results.

## Results

Each run gets its own folder, `results/<run_name>_<date_time>/`:

| File | Contents |
|---|---|
| `leaderboard.csv` | Every trial: hyperparameters, validation scores, epochs, training time, kept or not |
| `history.csv` | Every trial (and fold): training and validation loss per epoch |
| `test_scores.csv` | Kept models: test scores per output, in real units |
| `test_predictions.csv` | Test rows: inputs, true outputs and each kept model's predictions |
| `models/` | The kept model files |
| `scalers.pkl` | The fitted scalers, needed to use a kept model on new data |
| `data.yaml`, `dnn.yaml` | Copies of the configs used for this run |

## Analysis

The notebooks in `analysis/` read a run folder (by default the newest one):

| Notebook | Purpose |
|---|---|
| `1_all_models.ipynb` | Compare all trials: search progress, effect of each hyperparameter, training curves |
| `2_saved_models.ipynb` | Compare the kept models on the test set, to pick the best one |
| `3_single_model.ipynb` | Look closely at one model, and try it on your own inputs |
| `4_compare_runs.ipynb` | Compare the kept models of different runs (different data, inputs or settings) |

## Project layout

```
main.py              Runs the whole pipeline
configs/             data.yaml, dnn.yaml and their explanation
dnn_maker/
  config.py          Load and check the configs
  data.py            Load, split and scale the data
  model.py           Build a network from hyperparameters
  train.py           Train, score and test networks
  search.py          Hyperparameter search with Optuna
  results.py         Run folder, keeping models, saving results
analysis/            Notebooks to analyse a run
data/example.csv     Made-up dataset to try the program
results/             One folder per run
```

## Current limits

- Numeric input and output columns only (regression).
