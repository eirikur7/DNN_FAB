"""
DNN maker: train many neural networks on a CSV dataset, search for the best
hyperparameters, and save the best models with their results.

Usage:
    python main.py
    python main.py --data configs/data.yaml --dnn configs/dnn.yaml
"""

import argparse
import os

# Hide TensorFlow's startup messages. Must be set before TensorFlow is imported.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from dnn_maker.config import load_configs
from dnn_maker.data import load_data, split_data, scale_data
from dnn_maker.search import search_hyperparameters
from dnn_maker.train import evaluate_on_test
from dnn_maker.results import create_run_folder, keep_models, save_results, print_summary


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train and optimise neural networks on a CSV dataset.")
    parser.add_argument("--data", default="configs/data.yaml", help="Path to the data config.")
    parser.add_argument("--dnn", default="configs/dnn.yaml", help="Path to the DNN config.")
    return parser.parse_args()


def main():
    args = parse_arguments()

    data_config, dnn_config = load_configs(args.data, args.dnn)
    run_folder = create_run_folder(dnn_config["run_name"]) # New folder in results/

    data = load_data(data_config)

    # Divide the rows into three sets:
    #   train      - the networks learn from these rows
    #   validation - used to compare networks and to stop training when they stop improving
    #   test       - kept aside until the end, for an honest final score
    # With cross-validation (for small datasets), train and validation rows are put together
    # and divided into folds. Each fold takes a turn as the validation set.
    splits = split_data(data, data_config)

    # Rescale every column to a similar range (around 0, spread of about 1).
    # Networks train badly when columns have very different sizes, e.g. 0.001 next to 5000.
    # The scalers are fitted on the training rows only, so the other sets stay unseen,
    # and they are saved so predictions can be converted back to real units.
    splits, scalers = scale_data(splits)

    # Hyperparameters are the settings we choose before training: number of layers,
    # neurons per layer, learning rate, etc. They decide how well a network can learn.
    # The search trains many networks (trials), each with different hyperparameters
    # picked from the ranges in dnn.yaml, and scores each one on the validation set.
    # It learns from earlier trials which ranges work, and tries more around those.
    # With cross-validation a trial trains one network per fold and its score is the average.
    # The model it keeps is then trained on all train rows.
    trials = search_hyperparameters(splits, dnn_config, run_folder)

    # Every trial saves its model file. Here we decide which ones to keep, and delete the rest.
    # The rule is set by "keep_models" in dnn.yaml, with a number for each score (mae, rmse, mae_rmse):
    #   best_n         - keep the N best trials by each score, e.g. top 3 by mae
    #   within_percent - keep every trial within X% of the best score
    #   all            - keep every model file
    best_trials = keep_models(trials, dnn_config["keep_models"])
    test_scores, test_predictions = evaluate_on_test(best_trials, splits, scalers)

    # Save to the run folder:
    #   - hyperparameters and validation scores of every trial, kept or not
    #   - test scores and test predictions of the kept models
    #   - the scalers, needed to use the kept models on new data
    #   - a copy of both configs, so we know exactly how this run was made
    save_results(run_folder, trials, test_scores, test_predictions, scalers, data_config, dnn_config)
    print_summary(test_scores)


if __name__ == "__main__":
    main()
