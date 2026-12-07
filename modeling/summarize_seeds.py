"""Stage 1 results over seeds: classification and attribution, mean and std per detector.

Reads, for each seed, {det}_metrics.json and {det}_test_predictions.csv from train_single.py
and gradcam/summary.json from gradcam.py, in checkpoints/single/seed{seed}/.

Output in checkpoints/single/:
    stage1_per_seed.csv    one row per detector and seed
    stage1_summary.csv     mean and std over seeds, per detector

Usage:
    python summarize_seeds.py --seeds 42 43 44
"""

import argparse
import json

import numpy as np
import pandas as pd

from train import DETECTORS
from train_single import OUT_DIR, run_dir


def seed_row(seed, detector):
    run = run_dir(seed)
    metrics_path = run / f"{detector}_metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())
    preds = pd.read_csv(run / f"{detector}_test_predictions.csv")
    confidence = np.maximum(preds["p_u"], 1 - preds["p_u"])
    row = {"detector": detector, "seed": seed, **{k: metrics[k] for k in ("n", "accuracy", "f1", "auc", "ece")},
           "mean_confidence": float(confidence.mean()), "share_confidence_gt_0.99": float((confidence > 0.99).mean())}
    summary_path = run / "gradcam" / "summary.json"
    attribution = json.loads(summary_path.read_text()).get(detector) if summary_path.exists() else None
    if attribution:
        row.update(line_share=attribution["line_share_mean"],
                   line_share_pred_Pu=attribution["line_share_by_predicted_class"]["Pu"],
                   line_share_pred_U=attribution["line_share_by_predicted_class"]["U"],
                   enrichment=attribution["enrichment"],
                   share_above_1000kev=attribution.get("share_above_1000kev"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    rows = [row for det in DETECTORS for seed in args.seeds if (row := seed_row(seed, det)) is not None]
    if not rows:
        raise SystemExit("no results found; run train_single.py and gradcam.py first")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT_DIR / "stage1_per_seed.csv", index=False)

    numeric = per_seed.drop(columns="seed").groupby("detector", sort=False).agg(["mean", "std"])
    numeric.insert(0, ("n_seeds", ""), per_seed.groupby("detector", sort=False).size())
    numeric.columns = [f"{c}_{s}" if s else c for c, s in numeric.columns]
    numeric.to_csv(OUT_DIR / "stage1_summary.csv")

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        shown = ["accuracy", "auc", "ece", "share_confidence_gt_0.99", "line_share", "share_above_1000kev"]
        print(per_seed.groupby("detector", sort=False)[[c for c in shown if c in per_seed]].agg(["mean", "std"]))
    print(f"\nwrote {OUT_DIR / 'stage1_per_seed.csv'} and {OUT_DIR / 'stage1_summary.csv'}")


if __name__ == "__main__":
    main()
