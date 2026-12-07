"""Stage 1: one Pu-vs-U CNN per detector (NaI, CZT, HPGe), each trained only on its own spectra.

Same architecture and hyperparameters as model_build.py, without the detector input.

Data:
  - Pu and U spectra only.
  - Split 70 / 15 / 15 by physical count, stratified on material x phase. NaI and CZT share a
    count when session and midpoint time match (same digitizer, identical timestamps); an HPGe
    measurement joins the NaI/CZT count nearest in time within its session if that is within
    HPGE_MATCH_TOLERANCE_H, otherwise it is its own count. All detectors' recordings of one count
    therefore land in the same split, so test spectra are unseen on every detector. Counts with a
    missing base file on any detector always go to train.
  - Train uses base + gain, poisson, resolution copies. The mask augmentation is dropped: the
    low-energy (Am-241) region it acts on is already cut in create_modeling_data.py.
    Validation and test use base spectra only.
  - Train is balanced by duplicating the smaller class (Pu or U) up to the larger.

Seeds: the split always uses SPLIT_SEED (42), so every run shares one test set and the
Stage 2 teacher and student see the same counts; --seed sets only initialization, dropout,
augmentation order and duplication. Each seed writes to its own folder.

Output in modeling/checkpoints/single/seed{seed}/ (or --out-dir):
    physical_count_split.csv       count_id -> split, shared by all three detectors
    {det}_cnn_trained.keras        best-validation-loss weights
    {det}_history.csv              per-epoch metrics
    {det}_test_predictions.csv     path, count_id, label, P(U) per test spectrum
    {det}_metrics.json             test accuracy, F1, AUC, expected calibration error

Usage:
    python train_single.py --seed 42                 # all three detectors
    python train_single.py --seed 43 --detector NaI
"""

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from model_build import CHECKPOINT_DIR, SEED as SPLIT_SEED, build_model
from train import BATCH_SIZE, DETECTORS, LOG_EPSILON, binary_metrics, load_data, oversample

AUGMENTATIONS = ["base", "gain", "poisson", "resolution"]
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
EPOCHS = 50  # milestone setting
HPGE_MATCH_TOLERANCE_H = 0.5
OUT_DIR = CHECKPOINT_DIR / "single"
SPLIT_CSV = OUT_DIR / "physical_count_split.csv"
MEASUREMENT_KEY = ["detector", "session", "meas_idx"]


def run_dir(seed):
    """Folder holding one seed's models, predictions and Grad-CAM++ outputs."""
    return OUT_DIR / f"seed{seed}"


def assign_count_ids(df):
    """Add count_id: the physical count each row's measurement belongs to."""
    meas = df.drop_duplicates(MEASUREMENT_KEY)[MEASUREMENT_KEY + ["t_mid_h"]]
    ref = meas[meas["detector"] != "HPGe"].drop_duplicates(["session", "t_mid_h"])
    ids = {}
    for _, m in meas.iterrows():
        key = (m["detector"], m["session"], m["meas_idx"])
        if m["detector"] != "HPGe":
            ids[key] = f"s{m['session']:02d}_t{m['t_mid_h']:+06.2f}"
            continue
        same_session = ref[ref["session"] == m["session"]]
        dt = (same_session["t_mid_h"] - m["t_mid_h"]).abs()
        if len(dt) and dt.min() <= HPGE_MATCH_TOLERANCE_H:
            nearest = same_session.loc[dt.idxmin()]
            ids[key] = f"s{nearest['session']:02d}_t{nearest['t_mid_h']:+06.2f}"
        else:
            ids[key] = f"s{m['session']:02d}_hpge{m['meas_idx']:02d}"
    df = df.copy()
    df["count_id"] = [ids[k] for k in df[MEASUREMENT_KEY].itertuples(index=False, name=None)]
    return df


def split_counts(df, rng):
    """count_id -> train / val / test, stratified on material x phase."""
    measured = df.drop_duplicates(MEASUREMENT_KEY)
    has_base = set(df.loc[df["augmentation"] == "base", MEASUREMENT_KEY].itertuples(index=False, name=None))
    missing_base = {c for c, k in zip(measured["count_id"], measured[MEASUREMENT_KEY].itertuples(index=False, name=None))
                    if k not in has_base}
    counts = measured.drop_duplicates("count_id")[["count_id", "material", "phase"]]
    assignment = {}
    for _, stratum in counts.groupby(["material", "phase"], observed=True):
        ids = [c for c in stratum["count_id"] if c not in missing_base]
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n_test, n_val = round(TEST_FRACTION * len(ids)), round(VAL_FRACTION * len(ids))
        for i, c in enumerate(ids):
            assignment[c] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    for c in missing_base:
        assignment[c] = "train"
    return counts.assign(split=counts["count_id"].map(assignment))


def to_spectrum_inputs(df):
    spectra = np.log10(np.stack(df["spectrum"].to_numpy()) + LOG_EPSILON).astype(np.float32)[..., None]
    return {"spectrum": spectra}


def to_material_targets(df):
    return {"material": df["y_material"].to_numpy(np.float32)[:, None]}


def expected_calibration_error(y_true, p_u, n_bins=10):
    """Gap between confidence in the predicted class and accuracy, averaged over equal-width
    confidence bins weighted by how many predictions fall in each."""
    predicted_u = p_u >= 0.5
    confidence = np.where(predicted_u, p_u, 1 - p_u)
    correct = predicted_u == y_true.astype(bool)
    bin_index = np.minimum(((confidence - 0.5) / 0.5 * n_bins).astype(int), n_bins - 1)
    return float(sum((bin_index == b).mean() * abs(correct[bin_index == b].mean() - confidence[bin_index == b].mean())
                     for b in range(n_bins) if (bin_index == b).any()))


def train_detector(detector, df, split, epochs, seed, out_dir):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    in_split = df["count_id"].map(split.set_index("count_id")["split"])
    rows = df[df["detector"] == detector]
    train = rows[(in_split[rows.index] == "train") & rows["augmentation"].isin(AUGMENTATIONS)]
    val = rows[(in_split[rows.index] == "val") & (rows["augmentation"] == "base")]
    test = rows[(in_split[rows.index] == "test") & (rows["augmentation"] == "base")]
    balanced = oversample(train, ["y_material"], rng)
    print(f"\n=== {detector}_cnn seed {seed}: {len(train)} train spectra -> {len(balanced)} after duplication, "
          f"{len(val)} val, {len(test)} test")

    model = build_model("material", with_detector=False)
    model.get_layer("normalization").adapt(to_spectrum_inputs(train)["spectrum"])
    trained_path = out_dir / f"{detector}_cnn_trained.keras"
    model.fit(
        to_spectrum_inputs(balanced), to_material_targets(balanced),
        validation_data=(to_spectrum_inputs(val), to_material_targets(val)),
        epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(trained_path, monitor="val_loss", save_best_only=True),
            keras.callbacks.CSVLogger(out_dir / f"{detector}_history.csv"),
        ],
    )

    best = keras.models.load_model(trained_path)
    p_u = best.predict(to_spectrum_inputs(test), batch_size=BATCH_SIZE, verbose=0)["material"].ravel()
    y = test["y_material"].to_numpy()
    pd.DataFrame({"path": test["path"], "count_id": test["count_id"], "material": test["material"].astype(str),
                  "phase": test["phase"].astype(str), "y_material": y, "p_u": p_u}
                 ).to_csv(out_dir / f"{detector}_test_predictions.csv", index=False)
    metrics = {"seed": seed, "epochs": epochs, **binary_metrics(y, p_u), "ece": expected_calibration_error(y, p_u),
               "split_sizes": {"train": len(train), "train_after_duplication": len(balanced),
                               "val": len(val), "test": len(test)}}
    (out_dir / f"{detector}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{detector}_cnn test: accuracy {metrics['accuracy']:.3f}, F1 {metrics['f1']:.3f}, "
          f"AUC {metrics['auc']}, ECE {metrics['ece']:.3f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", choices=[*DETECTORS, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="training seed (the split is fixed)")
    parser.add_argument("--out-dir", type=Path, help="default: checkpoints/single/seed{seed}")
    args = parser.parse_args()

    out_dir = args.out_dir or run_dir(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = assign_count_ids(load_data())
    split = split_counts(df, np.random.default_rng(SPLIT_SEED))
    split.to_csv(SPLIT_CSV, index=False)
    split.to_csv(out_dir / SPLIT_CSV.name, index=False)
    print("physical counts per split:", split["split"].value_counts().to_dict())
    for detector in (DETECTORS if args.detector == "all" else [args.detector]):
        train_detector(detector, df, split, args.epochs, args.seed, out_dir)


if __name__ == "__main__":
    main()
