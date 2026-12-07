"""One physical count as recorded by each detector, in total counts per energy bin.

Counts are the rebinned counts kept on the common grid (170-2500 keV), i.e. the model's
spectrum before normalization. All panels share the y-axis, so the difference in counting
statistics between detectors is visible. No smoothing: empty CZT bins (common above ~1500 keV)
are left as gaps on the log axis.

Output: milestone/slides/figures/matched_count_three_detectors.pdf

Usage:
    python plot_matched_count.py                         # default count s14_t+25.25 (Pu, 25 h)
    python plot_matched_count.py --count-id s15_t+33.49
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import DATA_PATH, DETECTORS
from train_single import assign_count_ids

ENERGY_GRID = DATA_PATH.parent / "godiva_energy_grid_kev.npy"
OUT = Path(__file__).resolve().parents[1] / "milestone" / "slides" / "figures" / "matched_count_three_detectors.pdf"
MIN_KEV, MAX_KEV = 170.0, 2500.0
COLORS = {"NaI": "#b5504a", "CZT": "#e0a347", "HPGe": "#1f3768"}
LABELS = {"NaI": "NaI: low resolution", "CZT": "CZT: intermediate resolution", "HPGe": "HPGe: high resolution"}
SMOOTH_BINS = {}  # no smoothing: a moving average wider than the peaks hides CZT's resolution
LINES = [185.7, 375.0, 413.7]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count-id", default="s14_t+25.25")
    args = parser.parse_args()

    energy = np.load(ENERGY_GRID)
    df = pd.read_pickle(DATA_PATH)

    base = assign_count_ids(df[df["augmentation"] == "base"])
    rows = base[base["count_id"] == args.count_id].set_index("detector")
    assert len(rows), f"no base spectra for {args.count_id}"

    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(rows), 1, figsize=(6.8, 5.6), sharex=True, sharey=True)
    visible = (energy >= MIN_KEV) & (energy <= MAX_KEV)
    for ax, detector in zip(axes, [d for d in DETECTORS if d in rows.index]):
        row = rows.loc[detector]
        counts = np.asarray(row["spectrum"]) * row["grid_counts"]  # back to counts per bin
        if detector in SMOOTH_BINS:
            k = SMOOTH_BINS[detector]
            counts = np.convolve(counts, np.ones(k) / k, mode="same")
        shown = visible & (counts > 0)
        ax.semilogy(energy[shown], counts[shown], color=COLORS[detector], lw=1.1)
        ax.axvspan(30, MIN_KEV, color="#e8e6e1", lw=0)
        for line in LINES:
            ax.axvline(line, color="0.25", ls=":", lw=1)
        ax.text(0.98, 0.97, LABELS[detector],
                transform=ax.transAxes, ha="right", va="top", fontsize=13)
    axes[0].text(175, 1.02, "U-235\n186", transform=axes[0].get_xaxis_transform(), ha="right", va="bottom", color="0.3")
    axes[0].text(380, 1.02, "Pu-239\n375, 414", transform=axes[0].get_xaxis_transform(), ha="left", va="bottom", color="0.3")
    axes[-1].set(xlim=(30, MAX_KEV), ylim=(1e-2, 1e7), yticks=[1e-2, 1e1, 1e4, 1e7], xlabel="energy (keV)")
    fig.supylabel("counts per 2.4 keV bin (log)", fontsize=14, color="0.3")
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"saved {OUT}  ({args.count_id}: {rows['material'].iloc[0]}, {rows['phase'].iloc[0]})")


if __name__ == "__main__":
    main()
