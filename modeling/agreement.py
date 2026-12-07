"""Cross-detector agreement of Grad-CAM++ attributions on matching spectra, over seeds.

For every physical test count recorded by two detectors, compare the two detectors' models'
attribution maps (from gradcam.py). Every seed of detector A is compared with every seed of
detector B, and each detector's seeds are compared with each other: that within-detector,
cross-seed agreement is the ceiling, the agreement two models can reach when the only
difference between them is the training seed.

Measures, per matched count (maps are summed into the 128 Grad-CAM++ cells, ~19 keV each,
above the 170 keV cutoff):
    map_r          Pearson correlation of the two maps
    overlap        sum over cells of min(a, b), with each map summing to 1:
                   1 = identical, 0 = disjoint
    line masses    attribution inside each known-line window; the windows are the same for
                   both detectors, sized by the coarser one's resolution. The Pu-239 375 and
                   414 keV lines form one window, since they overlap at NaI resolution.
Per detector pair and seed pair, over counts:
    line_r {line}  the milestone's measure: Pearson correlation, over matched counts, between
                   the two detectors' attribution mass in one line window
    line_r         its mean over the line windows (not pooled: the Pu window always holds
                   more mass than the U window, which alone would make a pooled r high)
    unmatched      map_r and overlap between *different* counts of the same material: the
                   agreement expected without pairing. Matched minus unmatched is how much
                   the two models agree specifically about this count.

Output in checkpoints/single/agreement/ (or --out-dir):
    per_count.csv      one row per detector pair, seed pair and matched count
    per_seed_pair.csv  one row per detector pair and seed pair: means over counts and line_r
    summary.json       per detector pair: mean and std over seed pairs
    agreement.png      mean map_r and overlap, detector x detector (diagonal: across seeds)

Usage:
    python agreement.py --seeds 42 43 44                  # after gradcam.py for each seed
    python agreement.py --run-dirs checkpoints/single     # the one-seed milestone run
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gradcam import CELL_KEV, DETECTOR_MIN_KEV, FWHM_AT_662, GRID_EDGES_KEV
from train import DETECTORS
from train_single import OUT_DIR, run_dir

# known lines above the cutoff; a tuple is a band (both ends widened by the resolution)
AGREEMENT_LINES = {"U-235 186": (185.7, 185.7), "Pu-239 375/414": (375.0, 413.7)}
BINS_PER_CELL = 8


def load_attributions(run, detector):
    """Test attributions of one run's detector model, indexed by count_id, or None if absent."""
    path = run / "gradcam" / f"{detector}_attributions.npz"
    if not path.exists():
        return None
    saved = np.load(path, allow_pickle=True)
    if "count_ids" in saved:
        count_ids = saved["count_ids"]
    else:  # written before gradcam.py stored count ids
        preds = pd.read_csv(run / f"{detector}_test_predictions.csv").set_index("path")
        count_ids = preds.loc[saved["paths"], "count_id"].to_numpy()
    out = pd.DataFrame({"y": saved["y"], "p_u": saved["p_u"], "map": list(saved["maps"])},
                       index=pd.Index(count_ids, name="count_id"))
    return out[~out.index.duplicated()]


def to_cells(maps):
    """(n, 1024) grid maps -> (n, cells) summed per Grad-CAM++ cell, only cells above the cutoff."""
    cells = maps.reshape(len(maps), -1, BINS_PER_CELL).sum(axis=2)
    visible = GRID_EDGES_KEV[:-1].reshape(-1, BINS_PER_CELL).max(axis=1) >= min(DETECTOR_MIN_KEV.values())
    return cells[:, visible]


def common_windows(det_a, det_b):
    """Grid-bin masks for AGREEMENT_LINES, sized by the coarser of the two detectors."""
    centers = (GRID_EDGES_KEV[:-1] + GRID_EDGES_KEV[1:]) / 2
    fwhm = max(FWHM_AT_662[det_a], FWHM_AT_662[det_b])
    windows = {}
    for name, (lo, hi) in AGREEMENT_LINES.items():
        half = lambda e: max(fwhm * 662 * np.sqrt(e / 662), CELL_KEV / 2)
        windows[name] = (centers >= lo - half(lo)) & (centers <= hi + half(hi)) & (centers >= DETECTOR_MIN_KEV[det_a])
    return windows


def rowwise_r(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return np.divide((a * b).sum(axis=1), denom, out=np.full(len(a), np.nan), where=denom > 0)


def safe_r(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")


def pair_agreement(att_a, att_b, det_a, det_b):
    """Agreement between two models' attributions on the counts both saw.
    Returns (per-count DataFrame, dict of summaries over counts), or (None, None) if < 2 counts."""
    shared = att_a.index.intersection(att_b.index)
    if len(shared) < 2:
        return None, None
    a, b = att_a.loc[shared], att_b.loc[shared]
    maps_a, maps_b = np.stack(a["map"]), np.stack(b["map"])
    cells_a, cells_b = to_cells(maps_a), to_cells(maps_b)

    per_count = pd.DataFrame({
        "count_id": shared, "material": np.where(a["y"].to_numpy() == 1, "U", "Pu"),
        "pred_a": np.where(a["p_u"].to_numpy() >= 0.5, "U", "Pu"),
        "pred_b": np.where(b["p_u"].to_numpy() >= 0.5, "U", "Pu"),
        "map_r": rowwise_r(cells_a, cells_b),
        "overlap": np.minimum(cells_a, cells_b).sum(axis=1),
    })
    windows = common_windows(det_a, det_b)
    for name, mask in windows.items():
        per_count[f"mass_a {name}"] = maps_a[:, mask].sum(axis=1)
        per_count[f"mass_b {name}"] = maps_b[:, mask].sum(axis=1)

    summary = {"n_counts": len(shared), "map_r": float(np.nanmean(per_count["map_r"])),
               "overlap": float(per_count["overlap"].mean())}
    for name in windows:
        summary[f"line_r {name}"] = safe_r(per_count[f"mass_a {name}"].to_numpy(), per_count[f"mass_b {name}"].to_numpy())
    summary["line_r"] = float(np.nanmean([summary[f"line_r {name}"] for name in windows]))
    line_share_a = sum(per_count[f"mass_a {name}"] for name in windows)
    line_share_b = sum(per_count[f"mass_b {name}"] for name in windows)
    summary["line_share_abs_diff"] = float((line_share_a - line_share_b).abs().mean())

    # baseline: different counts of the same material
    same_material = per_count["material"].to_numpy()[:, None] == per_count["material"].to_numpy()[None, :]
    off_diagonal = same_material & ~np.eye(len(shared), dtype=bool)
    i, j = np.nonzero(off_diagonal)
    summary["unmatched_map_r"] = float(np.nanmean(rowwise_r(cells_a[i], cells_b[j]))) if len(i) else float("nan")
    summary["unmatched_overlap"] = float(np.minimum(cells_a[i], cells_b[j]).sum(axis=1).mean()) if len(i) else float("nan")
    return per_count, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", type=int, nargs="+", help="read checkpoints/single/seed{seed} for each")
    group.add_argument("--run-dirs", type=Path, nargs="+", help="folders written by train_single.py + gradcam.py")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR / "agreement")
    args = parser.parse_args()

    if args.run_dirs:
        runs = {"/".join(run.parts[-2:]): run for run in args.run_dirs}  # e.g. lamC0.5_lamH0/seed42
    else:
        runs = {str(seed): run_dir(seed) for seed in args.seeds}
    attributions = {(det, name): att for name, run in runs.items() for det in DETECTORS
                    if (att := load_attributions(run, det)) is not None}
    available = {det: [name for (d, name) in attributions if d == det] for det in DETECTORS}
    print("runs per detector:", available)

    rows, per_count = [], []
    for i, det_a in enumerate(DETECTORS):
        for det_b in DETECTORS[i:]:
            seed_pairs = (itertools.combinations(available[det_a], 2) if det_a == det_b else
                          itertools.product(available[det_a], available[det_b]))
            for seed_a, seed_b in seed_pairs:
                counts, summary = pair_agreement(attributions[det_a, seed_a], attributions[det_b, seed_b], det_a, det_b)
                if summary is None:
                    continue
                key = {"det_a": det_a, "det_b": det_b, "seed_a": seed_a, "seed_b": seed_b}
                rows.append({**key, **summary})
                per_count.append(counts.assign(**key))

    if not rows:
        raise SystemExit("no detector pair with matched test counts; run gradcam.py first")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_seed_pair = pd.DataFrame(rows)
    by_seed_pair.to_csv(args.out_dir / "per_seed_pair.csv", index=False)
    pd.concat(per_count).to_csv(args.out_dir / "per_count.csv", index=False)

    metrics = [c for c in by_seed_pair.columns if c not in ("det_a", "det_b", "seed_a", "seed_b")]
    summary = {}
    for (det_a, det_b), group in by_seed_pair.groupby(["det_a", "det_b"], sort=False):
        label = f"{det_a} across seeds" if det_a == det_b else f"{det_a} vs {det_b}"
        summary[label] = {"n_seed_pairs": len(group),
                          **{m: {"mean": float(group[m].mean()), "std": float(group[m].std(ddof=1)) if len(group) > 1 else None}
                             for m in metrics}}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'pair':<22}{'seed pairs':>11}{'counts':>8}{'map_r':>16}{'unmatched':>11}{'overlap':>16}{'line_r':>16}")
    for label, s in summary.items():
        fmt = lambda m: f"{s[m]['mean']:.3f}" + (f" ± {s[m]['std']:.3f}" if s[m]["std"] is not None else "")
        print(f"{label:<22}{s['n_seed_pairs']:>11}{s['n_counts']['mean']:>8.0f}{fmt('map_r'):>16}"
              f"{s['unmatched_map_r']['mean']:>11.3f}{fmt('overlap'):>16}{fmt('line_r'):>16}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric in zip(axes, ["map_r", "overlap"]):
        grid = np.full((len(DETECTORS), len(DETECTORS)), np.nan)
        means = by_seed_pair.groupby(["det_a", "det_b"])[metric].mean()
        for (det_a, det_b), value in means.items():
            grid[DETECTORS.index(det_a), DETECTORS.index(det_b)] = grid[DETECTORS.index(det_b), DETECTORS.index(det_a)] = value
        image = ax.imshow(grid, vmin=0 if metric == "overlap" else -1, vmax=1, cmap="viridis")
        for (r, c), value in np.ndenumerate(grid):
            if not np.isnan(value):
                ax.text(c, r, f"{value:.2f}", ha="center", va="center", color="w" if value < 0.5 else "k")
        ax.set(xticks=range(len(DETECTORS)), xticklabels=DETECTORS, yticks=range(len(DETECTORS)), yticklabels=DETECTORS,
               title={"map_r": "attribution-map correlation", "overlap": "attribution overlap"}[metric])
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Agreement on matched test counts (diagonal: same detector, different seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out_dir / "agreement.png", dpi=120)
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()
