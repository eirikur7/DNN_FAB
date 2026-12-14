"""
Load the two config files (data.yaml and dnn.yaml) and check that they make sense,
so mistakes are caught before any training starts.
"""

import yaml

DEFAULT_SPLIT = {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42}
KEEP_MODES = ["best_n", "within_percent", "all"]
SCORES = ["mae", "rmse", "mae_rmse"]


def load_configs(data_path, dnn_path):
    data_config = read_yaml(data_path)
    dnn_config = read_yaml(dnn_path)

    # Use the default for any split setting left out of data.yaml
    data_config["split"] = {**DEFAULT_SPLIT, **data_config.get("split", {})}

    check_data_config(data_config)
    check_dnn_config(dnn_config)
    return data_config, dnn_config


def read_yaml(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def check_data_config(config):
    require(config, ["path", "inputs", "outputs"], "data.yaml")

    overlap = set(config["inputs"]) & set(config["outputs"])
    if overlap:
        raise ValueError(f"data.yaml: columns cannot be both input and output: {sorted(overlap)}")

    split = config["split"]
    total = split["train"] + split["validation"] + split["test"]
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"data.yaml: train + validation + test must add up to 1, got {total}")

    cross_validation = config.get("cross_validation")
    if cross_validation and cross_validation.get("folds", 0) < 2:
        raise ValueError("data.yaml: cross_validation needs at least 2 folds")


def check_dnn_config(config):
    require(config, ["run_name", "start", "search", "training", "keep_models"], "dnn.yaml")

    metric = config["search"]["metric"]
    if metric not in SCORES:
        raise ValueError(f"dnn.yaml: search metric must be one of {SCORES}, got '{metric}'")

    mode = config["keep_models"]["mode"]
    if mode not in KEEP_MODES:
        raise ValueError(f"dnn.yaml: keep_models mode must be one of {KEEP_MODES}, got '{mode}'")

    unknown = [score for score in config["keep_models"].get("scores", {}) if score not in SCORES]
    if unknown:
        raise ValueError(f"dnn.yaml: unknown keep_models scores {unknown}, choose from {SCORES}")


def require(config, keys, file_name):
    missing = [key for key in keys if key not in config]
    if missing:
        raise ValueError(f"{file_name} is missing: {missing}")
