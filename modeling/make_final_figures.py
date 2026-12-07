"""Figures for the final presentation.

Reads the outputs of train_single.py, train_aligned.py, train_attribution.py, gradcam.py,
stage3_compare.py and deletion_test.py; nothing is retrained.

Output in "final report/slides/figures/":
    reading_alignment_{count}.pdf   one reading: CZT teacher, NaI before and after InfoNCE alignment
    reading_prior_{count}.pdf       one reading: NaI before and after the attribution prior
    mean_attribution.pdf            mean Grad-CAM++ map per condition, Pu and U test spectra
    region_shares.pdf               attribution share on signature lines / fission band / elsewhere
    transplant.pdf                  transplant-test flip rates per region and condition
    alignment_retrieval.pdf         CZT retrieval top-1 vs lambda (features do align)

Usage:
    python make_final_figures.py                       # readings s15_t+33.49 (U) and s14_t+25.25 (Pu), seed 42
    python make_final_figures.py --counts s15_t+33.49 --seed 43
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gradcam import DETECTOR_MIN_KEV, ENERGY_GRID, FISSION_PRODUCT_BAND_KEV, allowed_region
from model_build import CHECKPOINT_DIR
from train import DATA_PATH
from train_single import run_dir

OUT = Path(__file__).resolve().parents[1] / "final report" / "slides" / "figures"
SEEDS = [42, 43, 44]

# colors: validated categorical slots 1-3 (dataviz reference palette) + a neutral for "elsewhere"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#4d4d4d"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"
REGION_COLORS = {"Pu lines": BLUE, "U lines": ORANGE, "fission band": AQUA, "disallowed": NEUTRAL}

CONDITIONS = {  # label -> (run folder pattern with {seed}, detector)
    "CZT teacher": (str(CHECKPOINT_DIR / "single" / "seed{seed}"), "CZT"),
    "NaI before (λ = 0)": (str(CHECKPOINT_DIR / "aligned" / "lamC0_lamH0" / "seed{seed}"), "NaI"),
    "Aligned to CZT (λ_C = 1)": (str(CHECKPOINT_DIR / "aligned" / "lamC1_lamH0" / "seed{seed}"), "NaI"),
    "Aligned to CZT + HPGe (λ = 1)": (str(CHECKPOINT_DIR / "aligned" / "lamC1_lamH1" / "seed{seed}"), "NaI"),
    "Prior λ = 0.1": (str(CHECKPOINT_DIR / "attr_prior" / "lam0.1" / "seed{seed}"), "NaI"),
    "Prior λ = 1": (str(CHECKPOINT_DIR / "attr_prior" / "lam1" / "seed{seed}"), "NaI"),
    "Prior λ = 10": (str(CHECKPOINT_DIR / "attr_prior" / "lam10" / "seed{seed}"), "NaI"),
    "Hard mask": (str(CHECKPOINT_DIR / "attr_prior" / "hardmask" / "seed{seed}"), "NaI"),
}
STAGE3_KEYS = {  # stage3/ and deletion condition names for the labels above
    "CZT teacher": "CZT teacher", "NaI before (λ = 0)": "aligned/lamC0_lamH0",
    "Aligned to CZT (λ_C = 1)": "aligned/lamC1_lamH0", "Aligned to CZT + HPGe (λ = 1)": "aligned/lamC1_lamH1",
    "Prior λ = 0.1": "attr/lam0.1", "Prior λ = 1": "attr/lam1", "Prior λ = 10": "attr/lam10", "Hard mask": "attr/hardmask",
}
SHORT = {"CZT teacher": "CZT\nteacher", "NaI before (λ = 0)": "NaI\nbefore", "Aligned to CZT (λ_C = 1)": "Aligned\nCZT",
         "Aligned to CZT + HPGe (λ = 1)": "Aligned\nCZT+HPGe", "Prior λ = 0.1": "Prior\nλ=0.1", "Prior λ = 1": "Prior\nλ=1",
         "Prior λ = 10": "Prior\nλ=10", "Hard mask": "Hard\nmask"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlecolor": INK,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})

ENERGY = np.load(ENERGY_GRID)
ALLOWED = allowed_region("NaI")
BAND = (ENERGY >= FISSION_PRODUCT_BAND_KEV[0]) & ALLOWED
LINES_MASK = ALLOWED & ~BAND
X_RANGE = (150, 2500)


def run(label, seed):
    pattern, detector = CONDITIONS[label]
    return Path(pattern.format(seed=seed)), detector


def load_maps(label, seed):
    path, detector = run(label, seed)
    saved = np.load(path / "gradcam" / f"{detector}_attributions.npz", allow_pickle=True)
    preds = pd.read_csv(path / f"{detector}_test_predictions.csv").set_index("path")
    count_ids = saved["count_ids"] if "count_ids" in saved else preds.loc[saved["paths"], "count_id"].to_numpy()
    return pd.DataFrame({"count_id": count_ids, "y": saved["y"], "p_u": saved["p_u"], "path": saved["paths"],
                         "map": list(saved["maps"])})


def shade_regions(ax):
    """Light background for the allowed regions; drawn behind the data."""
    for mask, color in [(LINES_MASK, BLUE), (BAND, AQUA)]:
        ax.fill_between(ENERGY, 0, 1, where=mask, transform=ax.get_xaxis_transform(), color=color, alpha=0.10,
                        lw=0, zorder=0)


def style_axis(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(*X_RANGE)


def reading_figure(count_id, labels, seed, data, name, title):
    """Spectra of one reading on top, then one attribution row per model (own linear axis)."""
    rows = {label: load_maps(label, seed) for label in labels}
    found = {label: r[r["count_id"] == count_id] for label, r in rows.items()}
    missing = [label for label, r in found.items() if r.empty]
    if missing:
        print(f"{count_id}: not in the test set of {missing}; skipped")
        return
    material = "U" if found[labels[-1]]["y"].iloc[0] == 1 else "Pu"
    fig, axes = plt.subplots(len(labels) + 1, 1, figsize=(6.3, 0.5 * (len(labels) + 1) + 0.55), sharex=True,
                             gridspec_kw={"height_ratios": [1.4] + [1] * len(labels)})
    # spectra: NaI, and CZT if a CZT row is shown
    ax = axes[0]
    shade_regions(ax)
    for label in labels:
        detector = CONDITIONS[label][1]
        path = found[label]["path"].iloc[0]
        spectrum = data.loc[path, "spectrum"]
        visible = (ENERGY >= DETECTOR_MIN_KEV[detector]) & (spectrum > 0)
        if detector == "CZT":
            ax.semilogy(ENERGY[visible], spectrum[visible], color=ORANGE, lw=0.6, label="CZT spectrum")
        elif not ax.get_legend_handles_labels()[1].count("NaI spectrum"):
            ax.semilogy(ENERGY[visible], spectrum[visible], color=INK, lw=0.7, label="NaI spectrum")
    ax.set_ylabel("counts\n(norm.)", fontsize=6.5)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=6.5)
    ax.set_title(title.format(count=count_id, material=material), loc="left", fontsize=7.5, fontweight="bold")
    style_axis(ax)

    for ax, label in zip(axes[1:], labels):
        row = found[label].iloc[0]
        attribution = row["map"]
        shade_regions(ax)
        ax.fill_between(ENERGY, 0, attribution, step="mid", color=BLUE if CONDITIONS[label][1] == "NaI" else ORANGE,
                        alpha=0.85, lw=0)
        p_class = row["p_u"] if row["y"] == 1 else 1 - row["p_u"]
        shares = (attribution[LINES_MASK].sum(), attribution[BAND].sum(), attribution[~ALLOWED].sum())
        ax.text(0.995, 0.95, f"P(true class) {p_class:.3f}   lines {shares[0]:.2f} · 1.5–2.5 MeV {shares[1]:.2f} · "
                f"elsewhere {shares[2]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK)
        ax.text(0.005, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK)
        ax.set_ylim(0, attribution.max() * 1.35 if attribution.max() > 0 else 1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        style_axis(ax)
    axes[-1].set_xlabel("energy (keV)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.25), plt.Rectangle((0, 0), 1, 1, color=AQUA, alpha=0.25)]
    fig.legend(handles, ["Pu-239 / U-235 signature windows", "fission-product band 1.5–2.5 MeV"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.15)
    fig.savefig(OUT / f"{name}_{count_id}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / f"{name}_{count_id}.pdf")


def mean_attribution_figure():
    labels = ["CZT teacher", "NaI before (λ = 0)", "Aligned to CZT (λ_C = 1)", "Aligned to CZT + HPGe (λ = 1)",
              "Prior λ = 1", "Prior λ = 10", "Hard mask"]
    fig, axes = plt.subplots(len(labels), 2, figsize=(7.4, 5.6), sharex=True)
    for r, label in enumerate(labels):
        frames = pd.concat([load_maps(label, s) for s in SEEDS])
        for c, (material, y) in enumerate([("Pu", 0), ("U", 1)]):
            ax = axes[r, c]
            shade_regions(ax)
            mean = np.stack(frames.loc[frames["y"] == y, "map"]).mean(axis=0)
            ax.fill_between(ENERGY, 0, mean, step="mid", color=ORANGE if label == "CZT teacher" else BLUE, alpha=0.85, lw=0)
            ax.set_ylim(0, mean.max() * 1.3)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            style_axis(ax)
            if r == 0:
                ax.set_title(f"{material} test spectra (mean over 3 seeds)", fontweight="bold")
            if c == 0:
                ax.text(-0.01, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("energy (keV)")
    fig.tight_layout(rect=(0.17, 0, 1, 1), h_pad=0.2)
    fig.savefig(OUT / "mean_attribution.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / "mean_attribution.pdf")


def region_shares_figure():
    per_run = pd.read_csv(CHECKPOINT_DIR / "stage3" / "per_run.csv")
    labels = list(CONDITIONS)
    means = per_run.groupby("condition")[["signature_share", "fission_product_share", "outside_share"]].mean()
    fig, ax = plt.subplots(figsize=(4.4, 2.75))
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    parts = [("signature_share", "signature lines", BLUE), ("fission_product_share", "fission band 1.5–2.5 MeV", AQUA),
             ("outside_share", "elsewhere (penalized)", NEUTRAL)]
    for column, name, color in parts:
        values = np.array([means.loc[STAGE3_KEYS[l], column] for l in labels])
        ax.barh(y, values, left=left, color=color, height=0.68, label=name, edgecolor="white", linewidth=1.5)
        for yi, l0, v in zip(y, left, values):
            if v >= 0.07:
                ax.text(l0 + v / 2, yi, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white")
        left += values
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of Grad-CAM++ attribution (test, mean of 3 seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.16), ncol=3, frameon=False, fontsize=6.5,
              handlelength=1.2, columnspacing=1.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "region_shares.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / "region_shares.pdf")


def transplant_figure():
    d = pd.read_csv(CHECKPOINT_DIR / "stage3" / "deletion_per_run.csv")
    d = d[d["spectra"] == "all"]
    labels = [l for l in CONDITIONS if l != "CZT teacher"]
    series = [("Pu lines", "flip_rate", "Pu lines"), ("U lines", "flip_rate", "U lines"),
              ("fission band", "flip_rate", "fission band"),
              ("fission band", "control_flip_rate", "disallowed")]  # same-width block in 451-1500 keV
    names = {"Pu lines": "Pu-239 lines", "U lines": "U-235 lines", "fission band": "fission band 1.5–2.5 MeV",
             "disallowed": "disallowed block (same width)"}
    fig, ax = plt.subplots(figsize=(5.4, 2.45))
    x = np.arange(len(labels))
    width = 0.2
    for i, (region, column, key) in enumerate(series):
        rows = d[d["region"] == region].groupby("condition")[column]
        means = np.array([rows.mean()[STAGE3_KEYS[l]] for l in labels])
        stds = np.array([rows.std()[STAGE3_KEYS[l]] for l in labels])
        xs = x + (i - 1.5) * width
        ax.bar(xs, means, width=width * 0.9, color=REGION_COLORS[key], label=names[key], zorder=2)
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
        for xi, m, sd in zip(xs, means, np.nan_to_num(stds)):
            if m >= 0.15:
                ax.text(xi, m + sd + 0.015, f"{m:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(x, [SHORT[l] for l in labels])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("predictions flipped")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, frameon=False, fontsize=6.5, handlelength=1.2,
              columnspacing=1.0)
    ax.axvline(2.5, color=GRID, lw=1)
    fig.tight_layout()
    fig.savefig(OUT / "transplant.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / "transplant.pdf")


def retrieval_figure():
    runs = pd.read_csv(CHECKPOINT_DIR / "aligned" / "sweep_per_run.csv")
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    for teachers, lambda_h_zero, color, label in [("CZT", True, BLUE, "CZT teacher"), ("both", False, ORANGE, "CZT + HPGe")]:
        sel = runs[(runs["lambda_H"] == 0) if lambda_h_zero else (runs["lambda_H"] > 0) | (runs["lambda_C"] == 0)]
        g = sel.groupby("lambda_C")["CZT_retrieval_top1"]
        lam = g.mean().index.to_numpy()
        ax.errorbar(lam, g.mean(), yerr=g.std(), color=color, marker="o", ms=4, lw=1.5, capsize=2, label=label)
    ax.axhline(1 / 29, color=MUTED, ls="--", lw=0.8)
    ax.text(0.35, 1 / 29 + 0.008, "chance (1/29)", ha="left", fontsize=6.5, color=MUTED)
    ax.set(xlabel="alignment weight λ", ylabel="NaI→CZT retrieval top-1", ylim=(0, 0.3))
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
    fig.tight_layout()
    fig.savefig(OUT / "alignment_retrieval.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / "alignment_retrieval.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", nargs="+", default=["s15_t+33.49", "s14_t+25.25"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_pickle(DATA_PATH).set_index("path")

    for count_id in args.counts:
        reading_figure(count_id, ["CZT teacher", "NaI before (λ = 0)", "Aligned to CZT (λ_C = 1)",
                                  "Aligned to CZT + HPGe (λ = 1)"], args.seed, data, "reading_alignment",
                       "One {material} reading ({count}): before and after InfoNCE alignment")
        reading_figure(count_id, ["NaI before (λ = 0)", "Prior λ = 1", "Prior λ = 10", "Hard mask"], args.seed, data,
                       "reading_prior", "One {material} reading ({count}): before and after the attribution prior")
    mean_attribution_figure()
    region_shares_figure()
    transplant_figure()
    retrieval_figure()


if __name__ == "__main__":
    main()
