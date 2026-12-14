"""
Load the CSV, divide the rows into train / validation / test (or cross-validation folds),
and scale the columns.
"""

import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.preprocessing import StandardScaler

SETS = ["train", "validation", "test"]


def load_data(data_config):
    data = pd.read_csv(data_config["path"])

    columns = data_config["inputs"] + data_config["outputs"]
    split_column = data_config.get("split_column")
    if split_column:
        columns.append(split_column)
    group_columns = data_config.get("cross_validation", {}).get("group_columns", [])
    columns += group_columns

    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Columns not found in {data_config['path']}: {missing}")

    data = data[columns]

    not_numeric = [column for column in data_config["inputs"] + data_config["outputs"]
                   if not pd.api.types.is_numeric_dtype(data[column])]
    if not_numeric:
        raise ValueError(f"Input and output columns must contain numbers only: {not_numeric}")

    # Rows with an empty cell cannot be used for training
    rows_before = len(data)
    data = data.dropna()
    if len(data) < rows_before:
        print(f"Removed {rows_before - len(data)} rows with empty cells")

    return data


def split_data(data, data_config):
    split_column = data_config.get("split_column")
    if split_column:
        sets = split_by_column(data, split_column)
    else:
        sets = split_by_ratio(data, data_config["split"])

    # With cross-validation the validation rows join the train rows,
    # and the folds take turns as validation set instead
    cross_validation = data_config.get("cross_validation")
    if cross_validation:
        sets["train"] = pd.concat([sets["train"], sets.pop("validation")])

    splits = {}
    for name, rows in sets.items():
        splits[name] = {
            "inputs": rows[data_config["inputs"]],
            "outputs": rows[data_config["outputs"]],
        }
        print(f"{name}: {len(rows)} rows")

    if cross_validation:
        splits["folds"] = make_folds(sets["train"], cross_validation, data_config["split"]["seed"])
        print(f"cross-validation: {len(splits['folds'])} folds")

    return splits


def split_by_ratio(data, split):
    # First take off the test rows, then divide the rest into train and validation
    rest, test = train_test_split(data, test_size=split["test"], random_state=split["seed"])

    validation_share = split["validation"] / (split["train"] + split["validation"])
    train, validation = train_test_split(rest, test_size=validation_share, random_state=split["seed"])

    return {"train": train, "validation": validation, "test": test}


def split_by_column(data, split_column):
    unknown = set(data[split_column]) - set(SETS)
    if unknown:
        raise ValueError(f"Column '{split_column}' may only contain {SETS}, found: {sorted(unknown)}")

    sets = {name: data[data[split_column] == name] for name in SETS}

    empty = [name for name, rows in sets.items() if len(rows) == 0]
    if empty:
        raise ValueError(f"Column '{split_column}' has no rows for: {empty}")

    return sets


def make_folds(rows, cross_validation, seed):
    # Each fold is a pair: (positions of the rows to train on, positions of the rows to validate on)
    group_columns = cross_validation.get("group_columns")

    # Rows with the same values in the group columns (e.g. several shots of one sample) stay
    # in the same fold, so a network is never validated on a sample it has seen during training
    if group_columns:
        groups = rows[group_columns].astype(str).agg("-".join, axis=1)
        return list(GroupKFold(n_splits=cross_validation["folds"]).split(rows, groups=groups))

    folds = KFold(n_splits=cross_validation["folds"], shuffle=True, random_state=seed)
    return list(folds.split(rows))


def scale_data(splits):
    # A StandardScaler learns each column's mean and spread, then rescales the column
    # to mean 0 and spread 1. It learns from the training rows only.
    scalers = {
        "inputs": StandardScaler().fit(splits["train"]["inputs"]),
        "outputs": StandardScaler().fit(splits["train"]["outputs"]),
    }

    scaled_splits = dict(splits)  # keeps the folds, if there are any
    for name in SETS:
        if name in splits:
            scaled_splits[name] = {
                "inputs": scalers["inputs"].transform(splits[name]["inputs"]),
                "outputs": scalers["outputs"].transform(splits[name]["outputs"]),
            }

    return scaled_splits, scalers
