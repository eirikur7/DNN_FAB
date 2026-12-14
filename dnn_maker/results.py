"""
Create the run folder, decide which model files to keep, and save the results.
"""

import datetime
import os

import joblib
import pandas as pd
import yaml


def create_run_folder(run_name):
    date_time = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_folder = os.path.join("results", f"{run_name}_{date_time}")
    os.makedirs(os.path.join(run_folder, "models"))
    print(f"Results go to {run_folder}")
    return run_folder


def keep_models(trials, keep_config):
    mode = keep_config["mode"]

    if mode == "all":
        kept_numbers = {trial["number"] for trial in trials}
    else:
        kept_numbers = set()
        for score, number in keep_config["scores"].items():
            ranked = sorted(trials, key=lambda trial: trial["scores"][score])
            if mode == "best_n":
                chosen = ranked[:number]
            else:  # within_percent
                best = ranked[0]["scores"][score]
                chosen = [trial for trial in ranked if trial["scores"][score] <= best * (1 + number / 100)]
            kept_numbers.update(trial["number"] for trial in chosen)

    for trial in trials:
        trial["kept"] = trial["number"] in kept_numbers
        if not trial["kept"]:
            os.remove(trial["model_path"])

    print(f"Kept {len(kept_numbers)} of {len(trials)} models")
    return [trial for trial in trials if trial["kept"]]


def save_results(run_folder, trials, test_scores, test_predictions, scalers, data_config, dnn_config):
    leaderboard = pd.DataFrame([
        {
            "trial": trial["number"],
            "kept": trial["kept"],
            **trial["scores"],
            "epochs": trial["epochs"],
            "training_time": trial["training_time"],
            **trial["hyperparameters"],
        }
        for trial in trials
    ])
    leaderboard = leaderboard.sort_values(dnn_config["search"]["metric"])

    # One row per trial, fold and epoch: loss on the training rows and on the validation rows.
    # Without cross-validation every trial has a single fold.
    history_rows = []
    for trial in trials:
        for fold, fold_history in enumerate(trial["histories"], start=1):
            losses = zip(fold_history["loss"], fold_history["val_loss"])
            for epoch, (loss, val_loss) in enumerate(losses, start=1):
                history_rows.append({
                    "trial": trial["number"], "fold": fold, "epoch": epoch, "loss": loss, "val_loss": val_loss,
                })
    history = pd.DataFrame(history_rows)

    leaderboard.to_csv(os.path.join(run_folder, "leaderboard.csv"), index=False)
    history.to_csv(os.path.join(run_folder, "history.csv"), index=False)
    test_scores.to_csv(os.path.join(run_folder, "test_scores.csv"), index=False)
    test_predictions.to_csv(os.path.join(run_folder, "test_predictions.csv"), index=False)
    joblib.dump(scalers, os.path.join(run_folder, "scalers.pkl"))

    for file_name, config in [("data.yaml", data_config), ("dnn.yaml", dnn_config)]:
        with open(os.path.join(run_folder, file_name), "w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)


def print_summary(test_scores):
    print("\nTest scores of the kept models (real units):")
    print(test_scores.round(4).to_string(index=False))
