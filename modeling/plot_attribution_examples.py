"""Plot one physical count as seen by each detector, with that detector's Grad-CAM++ map overlaid.

Each figure has one row per detector that recorded the count. A row shows the spectrum
(log scale, grey) and the attribution map from that detector's own CNN (shaded), with the
known lines marked, on a shared energy axis, so the detectors' evidence can be compared for
the same physical sample at the same moment.

Reads the outputs of train_single.py and gradcam.py; nothing is recomputed.

Output: modeling/checkpoints/single/gradcam/examples/{count_id}.png

Usage:
    python plot_attribution_examples.py                         # every test count seen by all three detectors
    python plot_attribution_examples.py --count-id s15_t+33.49  # one count, whichever detectors have it
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gradcam import DETECTOR_MIN_KEV, ENERGY_GRID, KNOWN_LINES, OUT, line_windows
from train import DATA_PATH, DETECTORS
from train_single import OUT_DIR

X_RANGE_KEV = (150, 2500)  # full range the models see (cutoff 170 keV to grid end)
LINE_COLORS = {"U": "C1", "Pu": "C0"}


def lines_for(material):
    """Lines to mark: a Pu sample shows only Pu lines (plus the shared x-ray band); a U sample shows all,
    since an absent Pu line is also evidence for U."""
    if material == "Pu":
        return {name: line for name, line in KNOWN_LINES.items() if not name.startswith("U-")}
    return KNOWN_LINES


def load_detector(detector):
    """Test predictions joined with their attribution maps, indexed by path."""
    preds = pd.read_csv(OUT_DIR / f"{detector}_test_predictions.csv").set_index("path")
    saved = np.load(OUT / f"{detector}_attributions.npz", allow_pickle=True)
    preds["attribution"] = list(saved["maps"])
    return preds


def plot_count(count_id, by_detector, spectra, energy):
    detectors = [d for d in DETECTORS if (by_detector[d]["count_id"] == count_id).any()]
    fig, axes = plt.subplots(len(detectors), 1, figsize=(11, 2.6 * len(detectors)), sharex=True, squeeze=False)
    first = None
    for ax, detector in zip(axes[:, 0], detectors):
        row = by_detector[detector][by_detector[detector]["count_id"] == count_id].iloc[0]
        first = first if first is not None else row
        path = by_detector[detector].index[by_detector[detector]["count_id"] == count_id][0]
        spectrum = spectra.loc[path, "spectrum"]
        visible = spectrum > 0
        lines = lines_for(row["material"])
        windows = line_windows(detector, lines)

        ax.semilogy(energy[visible], spectrum[visible], color="0.35", lw=0.7)
        ax.set_ylabel(f"{detector}\ncounts (norm.)")
        attribution_ax = ax.twinx()
        attribution_ax.fill_between(energy, row["attribution"], step="mid", color="C3", alpha=0.35, lw=0)
        attribution_ax.set_ylim(0, row["attribution"].max() * 1.1 or 1)
        attribution_ax.set_ylabel("attribution\n(linear)", color="C3", fontsize=8)
        attribution_ax.tick_params(axis="y", colors="C3", labelsize=7)
        ax.fill_between(energy, 0, 1, where=windows, transform=ax.get_xaxis_transform(),
                        color="g", alpha=0.08)
        for name, line in lines.items():
            if isinstance(line, tuple) or line < DETECTOR_MIN_KEV[detector]:
                continue
            ax.axvline(line, color=LINE_COLORS[name.split("-")[0]], ls="--", lw=0.8)
            ax.text(line, 1.0, f"{line:.0f}", transform=ax.get_xaxis_transform(), fontsize=7, ha="center", va="bottom",
                    color=LINE_COLORS[name.split("-")[0]])
        ax.axvspan(X_RANGE_KEV[0], DETECTOR_MIN_KEV[detector], color="0.9")
        predicted = "U" if row["p_u"] >= 0.5 else "Pu"
        confidence = max(row["p_u"], 1 - row["p_u"])
        line_share = row["attribution"][windows].sum()
        ax.set_title(f"{detector} CNN predicts {predicted} ({confidence:.3f}); "
                     f"attribution on marked line windows {line_share:.2f}", fontsize=9, loc="left")

    axes[-1, 0].set(xlim=X_RANGE_KEV, xlabel="energy (keV)")
    dashed = "Pu-239 lines (blue)" if first["material"] == "Pu" else "Pu-239 (blue) and U-235 (orange) lines"
    fig.suptitle(f"Count {count_id}: {first['material']}, {first['phase']}-burst  "
                 f"\ngrey: spectrum (log); red: Grad-CAM++ attribution (linear); green: line windows; "
                 f"dashed: {dashed}; shaded left: below cutoff", fontsize=9)
    fig.tight_layout()
    out = OUT / "examples" / f"{count_id}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count-id")
    args = parser.parse_args()

    by_detector = {d: load_detector(d) for d in DETECTORS}
    paths = pd.concat(by_detector.values()).index
    spectra = pd.read_pickle(DATA_PATH).set_index("path").loc[paths, ["spectrum"]]
    energy = np.load(ENERGY_GRID)

    if args.count_id:
        count_ids = [args.count_id]
    else:
        count_ids = sorted(set.intersection(*(set(by_detector[d]["count_id"]) for d in DETECTORS)))
    for count_id in count_ids:
        print(f"saved {plot_count(count_id, by_detector, spectra, energy)}")


if __name__ == "__main__":
    main()
