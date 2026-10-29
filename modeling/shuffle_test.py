"""Shuffled-label sanity check: does label information reach the model by any route other
than the spectrum?

Same data, split, duplication, model, and epochs as train.py, with one change: the training
labels are randomly permuted across measurements (within each detector, so class balance is
unchanged). All augmented copies of a measurement share its new label. Validation and test
keep their true labels.

With the spectrum-label link broken, the model can memorize training labels but should score
near chance on validation and test. Chance here is the majority-class rate. If accuracy stays
well above it, labels are leaking through the pipeline (inputs, preprocessing, or scoring).

This does not test split design (near-duplicate or cross-detector leakage): a validation
spectrum's near-twin in training now carries a random label, so copying it doesn't help.

Output: modeling/checkpoints/shuffle_test_{model}.json, nothing else is written.

Usage:
    python shuffle_test.py                    # material model
    python shuffle_test.py --model phase
"""

import argparse
import json

import keras
import numpy as np
import pandas as pd

from model_build import CHECKPOINT_DIR, SEED, init_path
from train import (BATCH_SIZE, EPOCHS, MEASUREMENT_KEY, evaluate, load_data, make_splits,
                   oversample, to_inputs, to_targets)

SINGLE_TASK_MODELS = ["material", "phase"]


def shuffle_labels_by_measurement(train, head, rng):
    """Permute `y_{head}` across training measurements within each detector; every row
    (base and augmented) of a measurement gets that measurement's new label."""
    column = f"y_{head}"
    measurements = train.drop_duplicates(MEASUREMENT_KEY)[MEASUREMENT_KEY + [column]]
    shuffled = []
    for _, rows in measurements.groupby("detector"):
        rows = rows.copy()
        rows[column] = rng.permutation(rows[column].to_numpy())
        shuffled.append(rows)
    new_labels = pd.concat(shuffled).set_index(MEASUREMENT_KEY)[column]
    keys = list(train[MEASUREMENT_KEY].itertuples(index=False, name=None))
    shuffled_train = train.copy()
    shuffled_train[column] = new_labels.loc[keys].to_numpy()
    return shuffled_train


def majority_rate(df, head):
    y = df[f"y_{head}"].to_numpy()
    return float(max(y.mean(), 1 - y.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SINGLE_TASK_MODELS, default="material")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    head = args.model

    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    df = load_data()
    train, val, test = make_splits(df, rng)  # same split as train.py (same seed, same rng order)

    shuffled = shuffle_labels_by_measurement(train, head, rng)
    measurements = train.drop_duplicates(MEASUREMENT_KEY).index
    changed = float((shuffled.loc[measurements, f"y_{head}"] != train.loc[measurements, f"y_{head}"]).mean())
    balanced = oversample(shuffled, [f"y_{head}"], rng)
    print(f"=== shuffled-label {head}_cnn: {changed:.0%} of training measurements got a different label; "
          f"{len(balanced)} train rows after duplication, {len(val)} val, {len(test)} test")

    model = keras.models.load_model(init_path(head))
    model.get_layer("normalization").adapt(to_inputs(train)["spectrum"])
    history = model.fit(
        to_inputs(balanced), to_targets(balanced, [head]),
        validation_data=(to_inputs(val), to_targets(val, [head])),
        epochs=args.epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
    )

    # final-epoch weights: picking the best validation epoch would let validation luck creep in
    results = {
        "model": f"{head}_cnn",
        "training_measurements_relabelled": changed,
        "chance_level": {"val": majority_rate(val, head), "test": majority_rate(test, head)},
        "final_epoch": {k: float(v[-1]) for k, v in history.history.items()},
        "val_accuracy_by_epoch": [float(v) for v in history.history["val_accuracy"]],
        "test": evaluate(model, test, [head])[head],
    }
    out = CHECKPOINT_DIR / f"shuffle_test_{head}.json"
    out.write_text(json.dumps(results, indent=2))

    print(f"\nchance level (majority class): val {results['chance_level']['val']:.3f}, "
          f"test {results['chance_level']['test']:.3f}")
    print(f"final train accuracy {results['final_epoch']['accuracy']:.3f}, "
          f"val accuracy {results['final_epoch']['val_accuracy']:.3f}")
    print(f"test: {results['test']['overall']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
