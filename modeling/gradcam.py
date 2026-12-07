"""Grad-CAM++ attributions and confidence distributions for the single-detector CNNs.

For each test spectrum, Grad-CAM++ is computed on the last convolutional layer ("last_conv",
128 positions of 8 grid bins, ~22 keV each) for the predicted class. The score explained is
the pre-sigmoid output (logit) for U, negated when Pu is predicted: probabilities saturate near
1.0, where their gradients vanish, but logits do not. Each map is repeated onto the 1024-bin
grid, set to zero below the detector's cutoff, and normalized to sum to 1.

Physical grounding: the share of attribution inside windows around the known lines each
detector can see above its cutoff, divided by the share expected if attribution were spread
uniformly over the visible range ("enrichment"; 1 = no better than chance). Window half-width
is the larger of the detector's approximate FWHM at that energy and half a Grad-CAM cell
(windows narrower than one cell can't be resolved).

Output in {run dir}/gradcam/ (run dir: checkpoints/single/seed{seed}, or --run-dir):
    {det}_attributions.npz         maps (n_test x 1024), P(U), labels, paths, count ids
    {det}_mean_attribution.png     mean map per predicted class over the mean spectrum, line windows shaded
    confidence_distributions.png   predicted-class probability per detector
    summary.json                   line share, chance share, enrichment, per detector

Usage:
    python gradcam.py --seed 42                 # after train_single.py --seed 42
    python gradcam.py --run-dir checkpoints/single  # the original one-seed milestone run
"""

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import DATA_PATH, DETECTORS
from train_single import OUT_DIR, run_dir, to_spectrum_inputs

ENERGY_GRID = DATA_PATH.parent / "godiva_energy_grid_kev.npy"
_centers = np.load(ENERGY_GRID)  # written by create_modeling_data.py; linear grid
GRID_EDGES_KEV = np.append(_centers - (_centers[1] - _centers[0]) / 2, _centers[-1] + (_centers[1] - _centers[0]) / 2)
DETECTOR_MIN_KEV = {detector: 170.0 for detector in DETECTORS}  # matches MIN_KEV in create_modeling_data.py
CELL_KEV = 8 * (GRID_EDGES_KEV[1] - GRID_EDGES_KEV[0])  # one last_conv position
# approximate FWHM as a fraction of energy at 662 keV, scaled with sqrt(E)
FWHM_AT_662 = {"NaI": 0.075, "CZT": 0.03, "HPGe": 0.003}
# known lines (keV); entries with two values are bands
KNOWN_LINES = {
    "U-235 186": 185.7, "Pu-239 375": 375.0, "Pu-239 414": 413.7,
    "Pu-239 129": 129.3, "Pu/U K x-rays": (94.0, 118.0),
}
OUT = OUT_DIR / "gradcam"


def gradcam_plus_plus(model, spectra):
    """Grad-CAM++ maps on last_conv for the predicted class, shape (n, positions)."""
    head = model.get_layer("material")
    features = keras.Model(model.inputs, [model.get_layer("last_conv").output, model.get_layer("dropout").output])
    with tf.GradientTape() as tape:
        conv, penultimate = features(spectra, training=False)
        logit = tf.squeeze(tf.matmul(penultimate, head.kernel) + head.bias, -1)
        score = tf.where(logit >= 0, logit, -logit)  # explain the predicted class
    grads = tape.gradient(score, conv).numpy()
    conv = conv.numpy()
    g2, g3 = grads ** 2, grads ** 3
    denominator = 2 * g2 + (conv * g3).sum(axis=1, keepdims=True)
    alpha = g2 / np.where(denominator != 0, denominator, 1.0)
    weights = (alpha * np.maximum(grads, 0)).sum(axis=1)  # (n, channels)
    cam = np.maximum((conv * weights[:, None, :]).sum(axis=2), 0)  # (n, positions)
    return cam, tf.sigmoid(logit).numpy()


def to_grid(cam, detector):
    maps = np.repeat(cam, len(GRID_EDGES_KEV[:-1]) // cam.shape[1], axis=1)
    maps[:, GRID_EDGES_KEV[:-1] < DETECTOR_MIN_KEV[detector]] = 0.0
    totals = maps.sum(axis=1, keepdims=True)
    return np.divide(maps, totals, out=np.zeros_like(maps), where=totals > 0)


def line_windows(detector, lines=KNOWN_LINES):
    """Boolean mask over grid bins covering the given known lines visible to this detector."""
    centers = (GRID_EDGES_KEV[:-1] + GRID_EDGES_KEV[1:]) / 2
    mask = np.zeros(len(centers), dtype=bool)
    for line in lines.values():
        lo, hi = (line if isinstance(line, tuple) else
                  (line - (h := max(FWHM_AT_662[detector] * 662 * np.sqrt(line / 662), CELL_KEV / 2)), line + h))
        mask |= (centers >= lo) & (centers <= hi)
    return mask & (GRID_EDGES_KEV[:-1] >= DETECTOR_MIN_KEV[detector])


# Regions a Pu-vs-U model may legitimately rely on: the Pu-239 / U-235 gamma signatures above the
# cutoff (windows sized as in line_windows) and the high-energy fission-product band, whose
# makeup differs between Pu-239 and U-235 fission. Used by the attribution prior
# (train_attribution.py) and its evaluation.
SIGNATURE_LINES = {
    "U-235 186": 185.7, "U-235 205": 205.3, "Pu-239 203": 203.5, "Pu-239 345": 345.0,
    "Pu-239 375": 375.0, "Pu-239 393": 393.1, "Pu-239 414": 413.7,
}
FISSION_PRODUCT_BAND_KEV = (1500.0, 2500.0)


def allowed_region(detector):
    """Boolean mask over grid bins: signature-line windows or the fission-product band, above the cutoff."""
    centers = (GRID_EDGES_KEV[:-1] + GRID_EDGES_KEV[1:]) / 2
    lo, hi = FISSION_PRODUCT_BAND_KEV
    band = (centers >= lo) & (centers <= hi) & (GRID_EDGES_KEV[:-1] >= DETECTOR_MIN_KEV[detector])
    return line_windows(detector, SIGNATURE_LINES) | band


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, help="read checkpoints/single/seed{seed}")
    group.add_argument("--run-dir", type=Path, help="folder written by train_single.py")
    args = parser.parse_args()
    in_dir = args.run_dir or (run_dir(args.seed) if args.seed is not None else OUT_DIR)
    out = in_dir / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(DATA_PATH).set_index("path")
    energy = np.load(ENERGY_GRID)
    summary, confidences = {}, {}

    for detector in DETECTORS:
        model_path = in_dir / f"{detector}_cnn_trained.keras"
        if not model_path.exists():
            continue
        model = keras.models.load_model(model_path)
        preds = pd.read_csv(in_dir / f"{detector}_test_predictions.csv")
        test = df.loc[preds["path"]]
        cam, p_u = gradcam_plus_plus(model, to_spectrum_inputs(test))
        maps = to_grid(cam, detector)
        y = preds["y_material"].to_numpy()
        np.savez(out / f"{detector}_attributions.npz", maps=maps, p_u=p_u, y=y, paths=preds["path"].to_numpy(),
                 count_ids=preds["count_id"].to_numpy())

        windows = line_windows(detector)
        visible = GRID_EDGES_KEV[:-1] >= DETECTOR_MIN_KEV[detector]
        line_share = maps[:, windows].sum(axis=1)
        chance = windows.sum() / visible.sum()
        summary[detector] = {
            "n_test": int(len(y)),
            "line_share_mean": float(line_share.mean()),
            "line_share_by_predicted_class": {
                cls: float(line_share[(p_u >= 0.5) == is_u].mean()) if ((p_u >= 0.5) == is_u).any() else None
                for cls, is_u in [("Pu", False), ("U", True)]},
            "chance_share": float(chance),
            "enrichment": float(line_share.mean() / chance),
            "peak_attribution_kev_median": float(np.median(energy[maps.argmax(axis=1)])),
            "share_above_1000kev": float(maps[:, energy > 1000].sum(axis=1).mean()),
        }
        confidences[detector] = np.where(p_u >= 0.5, p_u, 1 - p_u)

        spectra = np.stack(test["spectrum"].to_numpy())
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax2 = ax.twinx()
        ax2.semilogy(energy, spectra.mean(axis=0), color="0.75", lw=0.8)
        ax2.set_ylabel("mean spectrum (log)", color="0.5")
        for cls, is_u, color in [("Pu", False, "C0"), ("U", True, "C1")]:
            chosen = (p_u >= 0.5) == is_u
            if chosen.any():
                ax.plot(energy, maps[chosen].mean(axis=0), color=color, lw=1.2, label=f"predicted {cls} (n={chosen.sum()})")
        ax.fill_between(energy, 0, 1, where=windows, transform=ax.get_xaxis_transform(), color="g", alpha=0.12,
                        label="known-line windows")
        ax.set(xlim=(DETECTOR_MIN_KEV[detector] - 10, GRID_EDGES_KEV[-1]), xlabel="keV", ylabel="mean Grad-CAM++ attribution",
               title=f"{detector} CNN: attribution share on known lines {line_share.mean():.2f} "
                     f"(chance {chance:.2f})")
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{detector}_mean_attribution.png", dpi=110)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(list(confidences.values()), bins=np.linspace(0.5, 1, 21), label=list(confidences), histtype="step", lw=1.5)
    ax.set(xlabel="probability of predicted class", ylabel="test spectra", title="Confidence distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "confidence_distributions.png", dpi=110)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
