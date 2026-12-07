"""Figures for final_slides_v2.tex (built slide by slide).

Output in "final report/slides/figures/":
    stage1_attribution_{count}_seed{seed}.pdf
        one test reading, the Stage 1 CNN of each detector (same architecture and training setup): its
        spectrum (log) overlaid on its Grad-CAM++ attribution. Without --count, the reading is the one
        where the three detectors' attributions differ most (all three classify it correctly).

Attribution is shown at the Grad-CAM++ native resolution: the last conv layer has 128 positions over
the 1024-bin grid, so the map is summed over cells of 8 bins (19.3 keV) and given in % of the total.
    stage2_attribution_{count}_seed{seed}.pdf
        the same reading: NaI without and with InfoNCE alignment (the lambda with the best CZT retrieval,
        see selected_lambda), and the frozen CZT and HPGe teachers.

    stage2_example_{CZT,HPGe}.pdf
        per teacher, the test reading where alignment moves NaI's attribution furthest toward that
        teacher's (see alignment_examples): NaI without and with alignment, and the teacher.

    stage3_attribution_{count}_seed{seed}.pdf
        the same reading: NaI unaligned, aligned, and trained with the attribution prior (SELECTED_PRIOR),
        and the frozen CZT teacher.

    stage4_attribution_{count}_seed{seed}.pdf
        the same reading through every stage: NaI baseline, aligned, prior, aligned to grounded teachers
        + prior (SELECTED_COMBINED), and the grounded CZT teacher.

The attribution panels of a figure share one y scale.

Usage:
    python make_v2_figures.py                          # most different reading over seeds 42/43/44
    python make_v2_figures.py --count s14_t+25.25 --seed 42
"""

import argparse
import itertools
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, LogLocator, MultipleLocator, NullLocator

from gradcam import DETECTOR_MIN_KEV, ENERGY_GRID, FISSION_PRODUCT_BAND_KEV, SIGNATURE_LINES, allowed_region
from train import DATA_PATH
from model_build import CHECKPOINT_DIR
from train_single import run_dir

ALIGNED = CHECKPOINT_DIR / "aligned"
PRIOR = CHECKPOINT_DIR / "attr_prior"
COMBINED = CHECKPOINT_DIR / "combined"
SELECTED_COMBINED = "lamC0.5_lamH0.5_attr1_grounded"  # Stage 4: aligned to grounded teachers + NaI's own prior
GROUNDED_TEACHERS = CHECKPOINT_DIR / "grounded_teachers" / "lam1"  # CZT / HPGe trained with the prior
SELECTED_PRIOR = "lam1"  # outside share 0.21 -> 0.05 from lambda 0.1 to 1; lambda 10 adds 0.03 at higher ECE

OUT = Path(__file__).resolve().parents[1] / "final report" / "slides" / "figures"
DETECTORS = ["NaI", "CZT", "HPGe"]
CELL = 8  # bins per Grad-CAM++ cell (1024 bins / 128 conv positions)
DISPLAY_BINS = 4  # spectra are drawn in 4-bin (9.6 keV) bins so sparse CZT tails read as one line
MAX_EMPTY = 0.10  # search: skip readings with more than 10% empty bins in 170-1000 keV on any detector

# Yale theme colors (beamerthemeYale.sty) for the attribution; neutrals for everything else
ATTR_FILL, ATTR_EDGE = "#286DC0", "#00356B"
INK, MUTED, SPECTRUM, BAND, GRID, LINE_COLOR = "#1a1a1a", "#6b6b6b", "#3c3c3c", "#ededed", "#dcdcdc", "#8c8c8c"
X_RANGE = (170, 2500)

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
    "mathtext.bf": "Helvetica:bold",
})


def reading(detector, seed, count_id, run=None):
    """One test reading from a run folder (default: the Stage 1 run of that seed)."""
    run = run or run_dir(seed)
    saved = np.load(run / "gradcam" / f"{detector}_attributions.npz", allow_pickle=True)
    hits = np.flatnonzero(saved["count_ids"] == count_id)
    if not len(hits):
        raise SystemExit(f"{count_id} is not in the {detector} test set of {run}")
    i = hits[0]
    return {"map": saved["maps"][i], "p_u": float(saved["p_u"][i]), "y": int(saved["y"][i]), "path": saved["paths"][i]}


def cells(attribution):
    """Attribution in % per Grad-CAM++ cell (8 bins)."""
    return 100 * attribution.reshape(-1, CELL).sum(axis=1)


def empty_fraction(spectrum, energy):
    window = (energy >= 170) & (energy <= 1000)  # CZT is sparse above 1 MeV on every count
    return float((spectrum[window] == 0).mean())


def most_different(seeds, data):
    """Readings in every detector's test set, classified correctly by all three; ranked by mean pairwise
    attribution overlap (shared mass, sum of the cell-wise minimum: 1 = identical maps, 0 = disjoint)."""
    rows = []
    for seed in seeds:
        saved = {d: np.load(run_dir(seed) / "gradcam" / f"{d}_attributions.npz", allow_pickle=True) for d in DETECTORS}
        common = set.intersection(*(set(saved[d]["count_ids"]) for d in DETECTORS))
        for count_id in sorted(common):
            r = {d: reading(d, seed, count_id) for d in DETECTORS}
            if not all((x["p_u"] >= 0.5) == (x["y"] == 1) for x in r.values()):
                continue
            if max(empty_fraction(data.loc[x["path"], "spectrum"], np.load(ENERGY_GRID)) for x in r.values()) > MAX_EMPTY:
                continue  # low-statistics count (e.g. the 2-min pre-burst CZT count): unreadable spectrum
            pairs = {f"{a}-{b}": np.minimum(cells(r[a]["map"]), cells(r[b]["map"])).sum() / 100
                     for a, b in itertools.combinations(DETECTORS, 2)}
            rows.append({"count": count_id, "seed": seed, **pairs, "mean_overlap": np.mean(list(pairs.values()))})
    ranked = pd.DataFrame(rows).sort_values("mean_overlap")
    print("candidates (all three correct), most different first:")
    print(ranked.round(2).to_string(index=False))
    return ranked.iloc[0]["count"], int(ranked.iloc[0]["seed"])


def selected_lambda():
    """Stage 2 condition with the best alignment on the test set: CZT retrieval top-1, then HPGe retrieval
    (accuracy and AUC are 1.000 for every lambda, so they cannot choose)."""
    sweep = pd.read_csv(ALIGNED / "sweep_summary.csv")
    sweep = sweep[sweep["condition"] != "lamC0_lamH0"]
    best = sweep.sort_values(["CZT_retrieval_top1_mean", "HPGe_retrieval_top1_mean"], ascending=False).iloc[0]
    return best["condition"]


def lambda_label(condition):
    lam_c, lam_h = (float(part[4:]) for part in condition.split("_"))
    return f"$\\lambda_C$ = {lam_c:g}, $\\lambda_H$ = {lam_h:g}"


def stage1_attribution(count_id, seed, data):
    panels = [(d, "", run_dir(seed), d) for d in DETECTORS]
    reading_figure(panels, count_id, seed, data, f"stage1_attribution_{count_id}_seed{seed}.pdf", (3.3, 2.9))


def stage2_attribution(count_id, seed, data):
    """The same reading: NaI without and with alignment (selected lambda), and the two frozen teachers."""
    condition = selected_lambda()
    panels = [("NaI", "no alignment ($\\lambda$ = 0)", ALIGNED / "lamC0_lamH0" / f"seed{seed}", "NaI"),
              ("NaI", f"aligned ({lambda_label(condition)})", ALIGNED / condition / f"seed{seed}", "NaI"),
              ("CZT", "teacher (frozen)", run_dir(seed), "CZT"),
              ("HPGe", "teacher (frozen)", run_dir(seed), "HPGe")]
    reading_figure(panels, count_id, seed, data, f"stage2_attribution_{count_id}_seed{seed}.pdf", (3.3, 3.5))


def stage3_attribution(count_id, seed, data):
    """The slide 9 reading: NaI unaligned, aligned (selected lambda), and with the attribution prior
    (trained without alignment)."""
    condition, lam = selected_lambda(), SELECTED_PRIOR[3:]
    panels = [("NaI", "no alignment, no prior", ALIGNED / "lamC0_lamH0" / f"seed{seed}", "NaI"),
              ("NaI", f"aligned ({lambda_label(condition)})", ALIGNED / condition / f"seed{seed}", "NaI"),
              ("NaI", f"attribution prior ($\\lambda_{{\\mathrm{{attr}}}}$ = {lam})", PRIOR / SELECTED_PRIOR / f"seed{seed}", "NaI"),
              ("CZT", "teacher (frozen)", run_dir(seed), "CZT")]
    reading_figure(panels, count_id, seed, data, f"stage3_attribution_{count_id}_seed{seed}.pdf", (3.3, 3.5))
    allowed = allowed_region("NaI")
    for bold, label, run, detector in panels:
        m = reading(detector, seed, count_id, run)["map"]
        print(f"  {label}: outside known regions {m[~allowed].sum():.2f}")


def stage4_attribution(count_id, seed, data):
    """The slide 9 reading across all stages: NaI baseline, aligned, prior, aligned + prior, and the CZT teacher."""
    condition = selected_lambda()
    panels = [("NaI", "baseline", ALIGNED / "lamC0_lamH0" / f"seed{seed}", "NaI"),
              ("NaI", "Stage 2: aligned", ALIGNED / condition / f"seed{seed}", "NaI"),
              ("NaI", "Stage 3: attribution prior", PRIOR / SELECTED_PRIOR / f"seed{seed}", "NaI"),
              ("NaI", "Stage 4: grounded teachers + prior",
               COMBINED / SELECTED_COMBINED / f"seed{seed}", "NaI"),
              ("CZT", "grounded teacher (frozen)", GROUNDED_TEACHERS / f"seed{seed}", "CZT")]
    reading_figure(panels, count_id, seed, data, f"stage4_attribution_{count_id}_seed{seed}.pdf", (3.3, 4.1))
    allowed = allowed_region("NaI")
    teacher = cells(reading("CZT", seed, count_id, GROUNDED_TEACHERS / f"seed{seed}")["map"])
    for bold, label, run, detector in panels[:-1]:
        m = reading(detector, seed, count_id, run)["map"]
        print(f"  {label}: outside {m[~allowed].sum():.2f}, shared with CZT "
              f"{np.minimum(cells(m), teacher).sum() / 100:.2f}")
    m = reading("CZT", seed, count_id, GROUNDED_TEACHERS / f"seed{seed}")["map"]
    print(f"  grounded CZT teacher: outside {m[~allowed_region('CZT')].sum():.2f}")


def alignment_examples(data, seeds):
    """Per teacher (CZT, HPGe): the test reading where alignment moves NaI's attribution furthest toward the
    teacher's: gain = overlap(NaI aligned, teacher) - overlap(NaI unaligned, teacher), selected lambda.
    Only readings all three models classify correctly, with readable spectra. Prints the ranking, the mean
    gain over all such readings and the share of NaI attribution outside the allowed regions."""
    condition, energy, allowed = selected_lambda(), np.load(ENERGY_GRID), allowed_region("NaI")
    rows = []
    for seed in seeds:
        before_run, after_run = ALIGNED / "lamC0_lamH0" / f"seed{seed}", ALIGNED / condition / f"seed{seed}"
        nai_ids = np.load(before_run / "gradcam" / "NaI_attributions.npz", allow_pickle=True)["count_ids"]
        for teacher in DETECTORS[1:]:
            teacher_ids = np.load(run_dir(seed) / "gradcam" / f"{teacher}_attributions.npz", allow_pickle=True)["count_ids"]
            for count_id in sorted(set(nai_ids) & set(teacher_ids)):
                before, after = (reading("NaI", seed, count_id, run) for run in (before_run, after_run))
                ref = reading(teacher, seed, count_id)
                if not all((x["p_u"] >= 0.5) == (x["y"] == 1) for x in (before, after, ref)):
                    continue
                if max(empty_fraction(data.loc[x["path"], "spectrum"], energy) for x in (before, ref)) > MAX_EMPTY:
                    continue
                overlap = lambda a: np.minimum(cells(a["map"]), cells(ref["map"])).sum() / 100
                rows.append({"teacher": teacher, "count": count_id, "seed": seed,
                             "overlap_before": overlap(before), "overlap_after": overlap(after),
                             "outside_before": before["map"][~allowed].sum(), "outside_after": after["map"][~allowed].sum()})
    table = pd.DataFrame(rows)
    table["gain"] = table["overlap_after"] - table["overlap_before"]
    picks = {}
    for teacher, group in table.groupby("teacher", sort=False):
        ranked = group.sort_values("gain", ascending=False)
        print(f"\n{teacher} teacher, {condition}: mean gain {ranked['gain'].mean():+.3f} over {len(ranked)} readings")
        print(ranked.head(5).round(2).to_string(index=False))
        picks[teacher] = (ranked.iloc[0]["count"], int(ranked.iloc[0]["seed"]))
    return picks


def stage2_examples(data, seeds):
    condition = selected_lambda()
    for teacher, (count_id, seed) in alignment_examples(data, seeds).items():
        panels = [("NaI", "no alignment ($\\lambda$ = 0)", ALIGNED / "lamC0_lamH0" / f"seed{seed}", "NaI"),
                  ("NaI", f"aligned ({lambda_label(condition)})", ALIGNED / condition / f"seed{seed}", "NaI"),
                  (teacher, "teacher (frozen)", run_dir(seed), teacher)]
        reading_figure(panels, count_id, seed, data, f"stage2_example_{teacher}.pdf", (3.3, 2.35),
                       legend_cols=2)


def reading_figure(panels, count_id, seed, data, name, size, legend_cols=4):
    """Milestone layout: one panel per model, its spectrum (log, left axis) overlaid on its attribution
    (%, right axis, one scale for all panels). panels: (bold name, label, run folder, detector)."""
    energy = np.load(ENERGY_GRID)
    readings = [reading(detector, seed, count_id, run) for _, _, run, detector in panels]
    material = "U" if readings[0]["y"] == 1 else "Pu"
    step = energy[1] - energy[0]
    centers = energy[::CELL] + (CELL - 1) * step / 2
    attribution = [cells(r["map"]) for r in readings]
    y_top = max(c.max() for c in attribution) * 1.15

    fig, axes = plt.subplots(len(panels), 1, figsize=size, sharex=True, gridspec_kw={"hspace": 0.38})
    for ax, (bold, label, _, detector), r, attr in zip(axes, panels, readings, attribution):
        # attribution: bars on the right axis (drawn first, below the spectrum), shared scale
        ax_a = ax.twinx()
        ax_a.axvspan(*FISSION_PRODUCT_BAND_KEV, color=BAND, lw=0, zorder=0)
        for e in SIGNATURE_LINES.values():
            ax_a.axvline(e, color=LINE_COLOR, lw=0.45, ls=(0, (2.5, 1.5)), zorder=1)
        ax_a.bar(centers, attr, width=CELL * step, color=ATTR_FILL, alpha=0.55, lw=0, zorder=2)
        ax_a.set_ylim(0, y_top)
        ax_a.yaxis.set_major_locator(MultipleLocator(5))
        ax_a.spines["right"].set_visible(True)
        ax_a.spines["right"].set_color(ATTR_EDGE)
        ax_a.tick_params(axis="y", colors=ATTR_EDGE)
        # spectrum: line on the left axis, drawn above the bars
        ax.set_zorder(ax_a.get_zorder() + 1)
        ax.patch.set_visible(False)
        spectrum = data.loc[r["path"], "spectrum"]
        coarse = spectrum.reshape(-1, DISPLAY_BINS).sum(axis=1)
        e_coarse = energy.reshape(-1, DISPLAY_BINS).mean(axis=1)
        visible = (e_coarse >= DETECTOR_MIN_KEV[detector]) & (coarse > 0)
        ax.semilogy(e_coarse[visible], coarse[visible], color=SPECTRUM, lw=0.5, zorder=3)
        lo, hi = np.percentile(coarse[visible], [1, 100])
        ax.set_ylim(lo * 0.5, hi * 3)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(*X_RANGE)
        ax.xaxis.set_major_locator(FixedLocator([500, 1000, 1500, 2000, 2500]))
        ax.xaxis.set_minor_locator(MultipleLocator(100))
        predicted = "U" if r["p_u"] >= 0.5 else "Pu"
        ax.set_title(f"$\\mathbf{{{bold}}}$  {label}", loc="left", fontsize=6.8, color=INK, pad=2.5)
        ax.set_title(f"predicts {predicted}, p = {max(r['p_u'], 1 - r['p_u']):.2f}", loc="right", fontsize=6.3,
                     color=MUTED, pad=2.5)

    axes[-1].set_xlabel("Energy (keV)")
    fig.text(0.0, 0.47, "Counts per 9.6 keV (normalized, log)", rotation=90, ha="left", va="center", fontsize=7, color=INK)
    fig.text(1.0, 0.47, "Attribution (% per 19 keV)", rotation=90, ha="right", va="center", fontsize=7,
             color=ATTR_EDGE)
    handles = [Line2D([], [], color=SPECTRUM, lw=0.8, label="Spectrum"),
               Patch(facecolor=ATTR_FILL, alpha=0.55, label="Grad-CAM++ attribution"),
               Line2D([], [], color=LINE_COLOR, lw=0.6, ls=(0, (2.5, 1.5)), label="U-235 / Pu-239 lines"),
               Patch(facecolor=BAND, label="Fission-product band")]
    top = axes[0].get_position().y1
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.035), ncol=legend_cols, frameon=False,
               fontsize=5.8, handlelength=1.4, columnspacing=0.9, handletextpad=0.4)

    path = OUT / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {path} (true class {material}); peak cell {y_top / 1.15:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", help="reading to show; default: the most different (see most_different)")
    parser.add_argument("--seed", type=int, default=42, help="seed of --count")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="seeds searched without --count")
    args = parser.parse_args()
    data = pd.read_pickle(DATA_PATH).set_index("path")
    count_id, seed = (args.count, args.seed) if args.count else most_different(args.seeds, data)
    stage1_attribution(count_id, seed, data)
    stage2_attribution(count_id, seed, data)
    stage2_examples(data, args.seeds)
    stage3_attribution(count_id, seed, data)
    stage4_attribution(count_id, seed, data)


if __name__ == "__main__":
    main()
