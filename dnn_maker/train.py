"""
Train one network, score it, and test the kept models on the test set.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_model(model, train, validation, hyperparameters, training_config):
    # Early stopping: stop when the validation loss has not improved for "patience" epochs,
    # then go back to the weights from the best epoch
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=training_config["patience"],
        restore_best_weights=True,
    )

    history = model.fit(
        train["inputs"],
        train["outputs"],
        validation_data=(validation["inputs"], validation["outputs"]),
        epochs=training_config["max_epochs"],
        batch_size=hyperparameters["batch_size"],
        callbacks=[early_stopping],
        verbose=0,
    )

    # Loss per epoch, for training and validation rows: {"loss": [...], "val_loss": [...]}
    return history.history


def train_final_model(model, train, hyperparameters, epochs):
    # Used with cross-validation: train on all rows for a fixed number of epochs.
    # There are no validation rows left, so no early stopping.
    model.fit(
        train["inputs"],
        train["outputs"],
        epochs=epochs,
        batch_size=hyperparameters["batch_size"],
        verbose=0,
    )


def score_model(model, data):
    # Scores in scaled units, so every output counts equally when averaged
    predictions = model.predict(data["inputs"], verbose=0)
    return compute_scores(data["outputs"], predictions)


def compute_scores(true, predicted):
    mae = mean_absolute_error(true, predicted)
    rmse = np.sqrt(mean_squared_error(true, predicted))
    return {
        "mae": mae,
        "rmse": rmse,
        "mae_rmse": (mae + rmse) / 2,
        "r2": r2_score(true, predicted),   # share of the variation explained, 1 is perfect
    }


def evaluate_on_test(best_trials, splits, scalers):
    input_names = scalers["inputs"].feature_names_in_
    output_names = scalers["outputs"].feature_names_in_

    # Convert back to real units, so the scores read as real errors per output
    test_inputs = scalers["inputs"].inverse_transform(splits["test"]["inputs"])
    true_outputs = scalers["outputs"].inverse_transform(splits["test"]["outputs"])

    # One row per test row: the inputs, the true outputs, then each kept model's predictions
    test_predictions = pd.DataFrame(test_inputs, columns=input_names)
    test_predictions[output_names] = true_outputs

    # One row per kept model per output
    test_scores = []

    for trial in best_trials:
        model = tf.keras.models.load_model(trial["model_path"])
        predictions = model.predict(splits["test"]["inputs"], verbose=0)
        predictions = scalers["outputs"].inverse_transform(predictions)

        for i, name in enumerate(output_names):
            scores = compute_scores(true_outputs[:, i], predictions[:, i])
            test_scores.append({"trial": trial["number"], "output": name, **scores})
            test_predictions[f"{name}_predicted_trial_{trial['number']}"] = predictions[:, i]

    return pd.DataFrame(test_scores), test_predictions
