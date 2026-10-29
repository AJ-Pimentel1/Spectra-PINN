"""Trains the three CNNs saved by model_build.py on the GODIVA Pu / U spectra.

Data (from data_cleaning/create_modeling_data.py):
  - Pu and U spectra only (Np, background, and Cs-137 are dropped), all three detectors.
  - Split 70 / 15 / 15 by measurement, stratified on material x phase x detector.
    All augmented copies of a measurement stay on its side of the split.
  - Train uses base + augmented spectra; validation and test use base spectra only.
    Measurements whose base file is missing always go to train.
  - Train is balanced by duplication: within each detector, rows of the smaller classes are
    resampled with replacement up to that detector's largest class. Each model balances its
    own labels (Pu/U, pre/post, or the four combinations for the shared CNN).
  - Input: log10(spectrum + 1e-6), then scalar standardization (fit on the training set).
  - Labels: material 1 = U, 0 = Pu; phase 1 = post, 0 = pre.

Training: up to EPOCHS epochs; the checkpoint with the lowest validation loss is kept.
Accuracy, F1, and AUC are reported on the validation set every epoch.

Output, per model, in modeling/checkpoints/:
    {name}_cnn_trained.keras    best-validation-loss weights
    {name}_history.csv          per-epoch train / validation metrics
    {name}_metrics.json         test metrics, overall and per detector

Usage:
    python train.py                  # train all three
    python train.py --model shared   # train one
"""

import argparse
import json

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from model_build import CHECKPOINT_DIR, SEED, TASKS, init_path

DATA_PATH = CHECKPOINT_DIR.parents[2] / "data" / "GODIVA_real_FissionProduct_spectra" / "godiva_modeling_df.pkl"
MATERIALS = ["Pu", "U"]  # label 0, 1
DETECTORS = ["NaI", "CZT", "HPGe"]
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
EPOCHS = 10
BATCH_SIZE = 64
LOG_EPSILON = 1e-6
MEASUREMENT_KEY = ["detector", "session", "meas_idx"]


def load_data():
    df = pd.read_pickle(DATA_PATH)
    df = df[df["material"].isin(MATERIALS)].copy()
    df["detector"] = df["detector"].astype(str)
    df["y_material"] = (df["material"] == "U").astype(np.float32)
    df["y_phase"] = (df["phase"] == "post").astype(np.float32)
    return df.reset_index(drop=True)


def split_measurements(df, rng):
    """Assign each measurement to train / val / test, stratified on material x phase x detector.
    Returns a Series mapping MEASUREMENT_KEY tuples to split names."""
    has_base = set(df.loc[df["augmentation"] == "base", MEASUREMENT_KEY].itertuples(index=False, name=None))
    measurements = df.drop_duplicates(MEASUREMENT_KEY)
    assignment = {}
    for _, stratum in measurements.groupby(["material", "phase", "detector"], observed=True):
        keys = [k for k in stratum[MEASUREMENT_KEY].itertuples(index=False, name=None) if k in has_base]
        no_base = [k for k in stratum[MEASUREMENT_KEY].itertuples(index=False, name=None) if k not in has_base]
        keys = [keys[i] for i in rng.permutation(len(keys))]
        n_test = round(TEST_FRACTION * len(keys))
        n_val = round(VAL_FRACTION * len(keys))
        for i, k in enumerate(keys):
            assignment[k] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for k in no_base:
            assignment[k] = "train"
    return pd.Series(assignment)


def make_splits(df, rng):
    assignment = split_measurements(df, rng)
    split = assignment.loc[list(df[MEASUREMENT_KEY].itertuples(index=False, name=None))].to_numpy()
    train = df[split == "train"]
    val = df[(split == "val") & (df["augmentation"] == "base")]
    test = df[(split == "test") & (df["augmentation"] == "base")]
    return train, val, test


def oversample(train, label_columns, rng):
    """Within each detector, duplicate rows of the smaller classes (random, with replacement)
    until every class matches that detector's largest class."""
    pieces = []
    for _, det_rows in train.groupby("detector"):
        groups = det_rows.groupby(label_columns)
        target = groups.size().max()
        for _, rows in groups:
            extra = rng.choice(rows.index, target - len(rows), replace=True)
            pieces.append(pd.concat([rows, train.loc[extra]]))
    return pd.concat(pieces)


def to_inputs(df):
    spectra = np.log10(np.stack(df["spectrum"].to_numpy()) + LOG_EPSILON).astype(np.float32)[..., None]
    detectors = keras.utils.to_categorical(df["detector"].map(DETECTORS.index), len(DETECTORS)).astype(np.float32)
    return {"spectrum": spectra, "detector": detectors}


def to_targets(df, heads):
    return {head: df[f"y_{head}"].to_numpy(np.float32)[:, None] for head in heads}


def binary_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        # AUC is undefined when a subset holds only one class
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
    }


def evaluate(model, test, heads):
    predictions = model.predict(to_inputs(test), batch_size=BATCH_SIZE, verbose=0)
    results = {}
    for head in heads:
        y_true = test[f"y_{head}"].to_numpy()
        y_prob = predictions[head].ravel()
        results[head] = {"overall": binary_metrics(y_true, y_prob)}
        for det in DETECTORS:
            mask = (test["detector"] == det).to_numpy()
            if mask.any():
                results[head][det] = binary_metrics(y_true[mask], y_prob[mask])
    return results


def train_model(model_name, df, epochs):
    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    heads = TASKS[model_name]
    train, val, test = make_splits(df, rng)
    balanced = oversample(train, [f"y_{head}" for head in heads], rng)
    print(f"\n=== {model_name}_cnn: {len(train)} train spectra -> {len(balanced)} after duplication, "
          f"{len(val)} val, {len(test)} test")

    model = keras.models.load_model(init_path(model_name))
    train_inputs = to_inputs(balanced)
    # fit the scalar normalization on the training set before duplication
    model.get_layer("normalization").adapt(to_inputs(train)["spectrum"])

    trained_path = CHECKPOINT_DIR / f"{model_name}_cnn_trained.keras"
    model.fit(
        train_inputs, to_targets(balanced, heads),
        validation_data=(to_inputs(val), to_targets(val, heads)),
        epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(trained_path, monitor="val_loss", save_best_only=True),
            keras.callbacks.CSVLogger(CHECKPOINT_DIR / f"{model_name}_history.csv"),
        ],
    )

    best = keras.models.load_model(trained_path)
    metrics = {
        "split_sizes": {"train": len(train), "train_after_duplication": len(balanced),
                        "val": len(val), "test": len(test)},
        "test": evaluate(best, test, heads),
    }
    (CHECKPOINT_DIR / f"{model_name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    for head in heads:
        print(f"{model_name}_cnn test {head}: {metrics['test'][head]['overall']}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*TASKS, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    df = load_data()
    for model_name in (TASKS if args.model == "all" else [args.model]):
        train_model(model_name, df, args.epochs)


if __name__ == "__main__":
    main()
