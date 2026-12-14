"""
Search for good hyperparameters: train many networks (trials), each with different
settings, and score each one on the validation set (or with cross-validation).
"""

import os
import time

import numpy as np
import optuna
import tensorflow as tf

from dnn_maker.model import build_model
from dnn_maker.train import train_model, train_final_model, score_model

# Only show warnings from Optuna and errors from TensorFlow, so the trial lines stay readable
optuna.logging.set_verbosity(optuna.logging.WARNING)
tf.get_logger().setLevel("ERROR")


def search_hyperparameters(splits, dnn_config, run_folder):
    search_config = dnn_config["search"]
    metric = search_config["metric"]

    # Trial 0 uses the start hyperparameters from dnn.yaml: the baseline to beat
    trials = [run_trial(0, dnn_config["start"], splits, dnn_config, run_folder)]

    # Optuna picks the hyperparameters of each new trial, based on how earlier trials scored
    def objective(optuna_trial):
        hyperparameters = suggest_hyperparameters(optuna_trial, search_config["space"])
        trial = run_trial(len(trials), hyperparameters, splits, dnn_config, run_folder)
        trials.append(trial)
        return trial["scores"][metric]

    timeout = search_config["timeout_minutes"]
    study = optuna.create_study(direction="minimize")
    study.optimize(
        objective,
        n_trials=search_config["n_trials"],
        timeout=timeout * 60 if timeout else None,
    )

    return trials


def suggest_hyperparameters(optuna_trial, space):
    values = {name: suggest_value(optuna_trial, name, options) for name, options in space.items()}

    # The search picks a number of layers and one width, used for every layer
    return {
        "layers": [values["units"]] * values["n_layers"],
        "activation": values["activation"],
        "learning_rate": values["learning_rate"],
        "batch_size": values["batch_size"],
        "dropout": values["dropout"],
    }


def suggest_value(optuna_trial, name, options):
    # A list means "one of these choices", {min, max} means "any value in this range"
    if isinstance(options, list):
        return optuna_trial.suggest_categorical(name, options)

    log = options.get("log", False)
    if isinstance(options["min"], int) and isinstance(options["max"], int):
        return optuna_trial.suggest_int(name, options["min"], options["max"], log=log)
    return optuna_trial.suggest_float(name, options["min"], options["max"], log=log)


def run_trial(number, hyperparameters, splits, dnn_config, run_folder):
    start_time = time.time()
    if "folds" in splits:
        model, scores, histories, epochs = train_with_cross_validation(hyperparameters, splits, dnn_config)
    else:
        model, scores, histories, epochs = train_with_validation_set(hyperparameters, splits, dnn_config)
    training_time = time.time() - start_time

    model_path = os.path.join(run_folder, "models", f"trial_{number}.keras")
    model.save(model_path)

    metric = dnn_config["search"]["metric"]
    print(f"Trial {number}: {metric} = {scores[metric]:.4f}  ({epochs} epochs, {training_time:.0f} s)")

    return {
        "number": number,
        "hyperparameters": hyperparameters,
        "scores": scores,
        "epochs": epochs,
        "training_time": training_time,
        "histories": histories,   # one loss history per trained network (one per fold with cross-validation)
        "model_path": model_path,
    }


def train_with_validation_set(hyperparameters, splits, dnn_config):
    model = new_model(hyperparameters, splits, dnn_config)
    history = train_model(model, splits["train"], splits["validation"], hyperparameters, dnn_config["training"])
    scores = score_model(model, splits["validation"])
    return model, scores, [history], best_epoch(history)


def train_with_cross_validation(hyperparameters, splits, dnn_config):
    # Train one network per fold, each time with a different fold as validation set
    fold_scores = []
    histories = []
    for train_rows, validation_rows in splits["folds"]:
        train = select_rows(splits["train"], train_rows)
        validation = select_rows(splits["train"], validation_rows)

        model = new_model(hyperparameters, splits, dnn_config)
        history = train_model(model, train, validation, hyperparameters, dnn_config["training"])
        fold_scores.append(score_model(model, validation))
        histories.append(history)

    # The trial's score is the average over all folds
    scores = {name: float(np.mean([fold[name] for fold in fold_scores])) for name in fold_scores[0]}

    # The model we keep is trained on all rows, for the average best epoch of the folds
    epochs = round(np.mean([best_epoch(history) for history in histories]))
    model = new_model(hyperparameters, splits, dnn_config)
    train_final_model(model, splits["train"], hyperparameters, epochs)

    return model, scores, histories, epochs


def new_model(hyperparameters, splits, dnn_config):
    # Free the memory of the previous network before building a new one
    tf.keras.backend.clear_session()

    n_inputs = splits["train"]["inputs"].shape[1]
    n_outputs = splits["train"]["outputs"].shape[1]
    return build_model(hyperparameters, n_inputs, n_outputs, dnn_config["training"]["loss"])


def select_rows(data, rows):
    return {"inputs": data["inputs"][rows], "outputs": data["outputs"][rows]}


def best_epoch(history):
    # The epoch with the lowest validation loss (counting from 1)
    return int(np.argmin(history["val_loss"])) + 1
