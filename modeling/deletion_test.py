"""Transplant test: which energy regions do the NaI models' predictions actually depend on?

The attribution prior trains on the same kind of quantity that the line-share metrics measure,
so those metrics cannot show whether the model *uses* the allowed regions. This test asks the
model directly. For each test spectrum, one region at a time is replaced by the same region of
a test spectrum of the *other* material (N_DONORS random donors, averaged), the spectrum is
renormalized to unit total, and the model is rerun. If the model relies on that region, its
prediction moves toward the other material.

(Smoothing a region instead does not work for NaI: the Pu-239 signature at 345-414 keV is a
broad excess at NaI resolution, and a running median keeps most of it.)

Regions (NaI windows, as in gradcam.allowed_region):
    Pu lines        Pu-239 345, 375, 393, 414 keV windows
    U lines         U-235 186, 205 keV windows
    fission band    1500-2500 keV
    control         for each region above, N_CONTROLS placements of a block of the same width,
                    entirely in the disallowed range (above the cutoff, outside allowed regions)
Per model and region: mean drop of the true-class logit (logit for U, -logit for Pu), share of
predictions that flip, the same for the controls, and excess_drop = drop - control drop.

Models: every condition in checkpoints/aligned/ and checkpoints/attr_prior/, per seed.

Output in checkpoints/stage3/:
    deletion_per_run.csv    one row per condition, seed and region
    deletion_summary.csv    mean and std over seeds

Usage:
    python deletion_test.py --seeds 42 43 44
"""

import argparse

import keras
import numpy as np
import pandas as pd

from gradcam import (DETECTOR_MIN_KEV, ENERGY_GRID, FISSION_PRODUCT_BAND_KEV, GRID_EDGES_KEV, allowed_region,
                     line_windows)
from stage3_compare import OUT, ROOTS
from train import DATA_PATH, LOG_EPSILON

DETECTOR = "NaI"
N_CONTROLS = 20
N_DONORS = 5
REGION_LINES = {
    "Pu lines": {"Pu-239 345": 345.0, "Pu-239 375": 375.0, "Pu-239 393": 393.1, "Pu-239 414": 413.7},
    "U lines": {"U-235 186": 185.7, "U-235 205": 205.3},
}


def regions():
    energy = np.load(ENERGY_GRID)
    out = {name: line_windows(DETECTOR, lines) for name, lines in REGION_LINES.items()}
    out["fission band"] = (energy >= FISSION_PRODUCT_BAND_KEV[0]) & (energy <= FISSION_PRODUCT_BAND_KEV[1])
    return out


def control_blocks(width, disallowed, rng):
    """N_CONTROLS contiguous blocks of `width` bins lying entirely in the disallowed range."""
    starts = [s for s in range(len(disallowed) - width + 1) if disallowed[s:s + width].all()]
    if not starts:
        return []
    chosen = rng.choice(starts, size=min(N_CONTROLS, len(starts)), replace=False)
    blocks = []
    for s in chosen:
        block = np.zeros(len(disallowed), dtype=bool)
        block[s:s + width] = True
        blocks.append(block)
    return blocks


def donors(y, rng):
    """(N_DONORS, n) indices of other-material spectra to take each region from."""
    other = {label: np.flatnonzero(y != label) for label in (0, 1)}
    return np.stack([[rng.choice(other[label]) for label in y] for _ in range(N_DONORS)])


def logits(model, spectra):
    x = np.log10(spectra + LOG_EPSILON).astype(np.float32)[..., None]
    p = model.predict({"spectrum": x}, batch_size=256, verbose=0)["material"].ravel().astype(np.float64)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def transplant(spectra, donor, mask):
    out = spectra.copy()
    out[:, mask] = spectra[donor][:, mask]
    return out / out.sum(axis=1, keepdims=True)


def true_class_logit_drop(model, spectra, sign, base, donor_sets, mask):
    """Mean over donors of: per-spectrum drop in true-class logit, and whether it flipped."""
    drops, flips = [], []
    for donor in donor_sets:
        moved = sign * logits(model, transplant(spectra, donor, mask))
        drops.append(base - moved)
        flips.append((base > 0) != (moved > 0))
    return np.mean(drops, axis=0), np.mean(flips, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    data = pd.read_pickle(DATA_PATH).set_index("path")
    visible = GRID_EDGES_KEV[:-1] >= DETECTOR_MIN_KEV[DETECTOR]
    disallowed = visible & ~allowed_region(DETECTOR)
    rng = np.random.default_rng(0)
    named = regions()
    controls = {name: control_blocks(int(mask.sum()), disallowed, rng) for name, mask in named.items()}
    for name, blocks in controls.items():
        print(f"{name}: {named[name].sum()} bins, {len(blocks)} control placements")

    rows = []
    for root, path in ((r, p) for r, p in ROOTS.items() if p.exists()):
        for cond_dir in sorted(p for p in path.iterdir() if p.is_dir() and p.name.startswith(("lam", "hardmask"))):
            for seed in args.seeds:
                run = cond_dir / f"seed{seed}"
                model_path = run / f"{DETECTOR}_cnn_trained.keras"
                if not model_path.exists():
                    continue
                model = keras.models.load_model(model_path)
                preds = pd.read_csv(run / f"{DETECTOR}_test_predictions.csv")
                spectra = np.stack(data.loc[preds["path"], "spectrum"].to_numpy()).astype(np.float64)
                y = preds["y_material"].to_numpy().astype(int)
                sign = np.where(y == 1, 1.0, -1.0)
                donor_sets = donors(y, np.random.default_rng(seed))
                base = sign * logits(model, spectra)
                for name, mask in named.items():
                    drop, flip = true_class_logit_drop(model, spectra, sign, base, donor_sets, mask)
                    control = [true_class_logit_drop(model, spectra, sign, base, donor_sets, block)
                               for block in controls[name]]
                    control_drop = float(np.mean([c[0].mean() for c in control])) if control else np.nan
                    for subset, keep in [("all", y >= 0), ("Pu", y == 0), ("U", y == 1)]:
                        rows.append({"condition": f"{root}/{cond_dir.name}", "seed": seed, "region": name,
                                     "spectra": subset, "base_logit": float(base[keep].mean()),
                                     "logit_drop": float(drop[keep].mean()), "flip_rate": float(flip[keep].mean()),
                                     "control_logit_drop": float(np.mean([c[0][keep].mean() for c in control])),
                                     "control_flip_rate": float(np.mean([c[1][keep].mean() for c in control])),
                                     "excess_drop": float(drop[keep].mean() - np.mean([c[0][keep].mean() for c in control]))})
                print(f"done {root}/{cond_dir.name} seed {seed}")

    OUT.mkdir(exist_ok=True)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(OUT / "deletion_per_run.csv", index=False)
    metrics = ["base_logit", "logit_drop", "flip_rate", "control_logit_drop", "control_flip_rate", "excess_drop"]
    summary = per_run.groupby(["condition", "region", "spectra"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.to_csv(OUT / "deletion_summary.csv")
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.float_format", "{:.2f}".format):
        shown = per_run[per_run["spectra"] == "all"]
        print(shown.groupby(["condition", "region"], sort=False)[["logit_drop", "flip_rate", "control_logit_drop",
                                                                  "control_flip_rate"]].mean().unstack())
    print(f"\nwrote {OUT / 'deletion_summary.csv'}")


if __name__ == "__main__":
    main()
