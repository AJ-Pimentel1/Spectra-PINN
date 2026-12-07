"""Stage 3: NaI attributions before vs after alignment (Stage 2) and the attribution prior.

Conditions: every folder in checkpoints/aligned/ (InfoNCE alignment, "aligned/lamC.._lamH..")
checkpoints/attr_prior/ (attribution prior, "attr/lam.." and "attr/hardmask") and checkpoints/combined/
(Stage 4: alignment + prior, "combined/lamC.._lamH.._attr.."), each with
seed{s}/ subfolders on which gradcam.py --run-dir has been run. Per condition and seed:
  - line_share, by predicted class, share above 1000 keV: from gradcam/summary.json (the
    milestone windows: U-235 186, Pu-239 375, 414 keV)
  - allowed_share = signature_share + fission_product_share, and outside_share: Grad-CAM++ mass
    in the regions of gradcam.allowed_region (signature-line windows; 1500-2500 keV) and outside
  - agreement with the CZT teacher of the same seed (checkpoints/single/seed{s}) on the 29
    matched test counts: map_r, overlap, line_r, and the same-material unmatched baseline
  - agreement with the unaligned NaI model of the same seed (aligned/lamC0_lamH0), with the
    seed-to-seed agreement of that model as reference ("unaligned across seeds")
The CZT and HPGe teachers are added as reference rows, and the grounded teachers
(checkpoints/grounded_teachers/lam1, train_attribution.py --detector) when gradcam.py has run on them.

Output in checkpoints/stage3/:
    per_run.csv     one row per condition and seed
    summary.csv     mean and std over seeds, per condition

Usage:
    python stage3_compare.py --seeds 42 43 44
"""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from agreement import load_attributions, pair_agreement
from gradcam import ENERGY_GRID, FISSION_PRODUCT_BAND_KEV, allowed_region
from model_build import CHECKPOINT_DIR
from train_single import run_dir

ROOTS = {"aligned": CHECKPOINT_DIR / "aligned", "attr": CHECKPOINT_DIR / "attr_prior",
         "combined": CHECKPOINT_DIR / "combined"}
BASELINE = "aligned/lamC0_lamH0"
GROUNDED_TEACHERS = CHECKPOINT_DIR / "grounded_teachers" / "lam1"  # train_attribution.py --detector CZT / HPGe
OUT = CHECKPOINT_DIR / "stage3"
METRICS = ["accuracy", "ece", "mean_confidence", "line_share", "line_share_pred_Pu", "line_share_pred_U",
           "share_above_1000kev", "signature_share", "fission_product_share", "outside_share",
           "vs_CZT_map_r", "vs_CZT_unmatched_map_r", "vs_CZT_overlap", "vs_CZT_line_r",
           "vs_unaligned_map_r", "vs_unaligned_overlap"]


def condition_dir(condition):
    root, name = condition.split("/", 1)
    return ROOTS[root] / name


def attribution_summary(run, detector):
    s = json.loads((run / "gradcam" / "summary.json").read_text())[detector]
    maps = np.load(run / "gradcam" / f"{detector}_attributions.npz", allow_pickle=True)["maps"]
    energy = np.load(ENERGY_GRID)
    allowed = allowed_region(detector)
    band = (energy >= FISSION_PRODUCT_BAND_KEV[0]) & allowed
    out = {"line_share": s["line_share_mean"], "line_share_pred_Pu": s["line_share_by_predicted_class"]["Pu"],
           "line_share_pred_U": s["line_share_by_predicted_class"]["U"], "share_above_1000kev": s["share_above_1000kev"],
           "signature_share": float(maps[:, allowed & ~band].sum(axis=1).mean()),
           "fission_product_share": float(maps[:, band].sum(axis=1).mean()),
           "outside_share": float(maps[:, ~allowed].sum(axis=1).mean())}
    metrics_path = run / f"{detector}_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        preds = pd.read_csv(run / f"{detector}_test_predictions.csv")
        out.update(accuracy=m["accuracy"], ece=m["ece"],
                   mean_confidence=float(np.maximum(preds["p_u"], 1 - preds["p_u"]).mean()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    conditions = [f"{root}/{p.name}" for root, path in ROOTS.items() if path.exists()
                  for p in sorted(path.iterdir()) if p.is_dir() and p.name.startswith(("lam", "hardmask"))]
    print("conditions:", conditions)
    rows = []
    for seed in args.seeds:
        teacher = load_attributions(run_dir(seed), "CZT")
        unaligned = load_attributions(condition_dir(BASELINE) / f"seed{seed}", "NaI")
        rows.append({"condition": "CZT teacher", "seed": seed, **attribution_summary(run_dir(seed), "CZT")})
        rows.append({"condition": "HPGe teacher", "seed": seed, **attribution_summary(run_dir(seed), "HPGe")})
        grounded = GROUNDED_TEACHERS / f"seed{seed}"
        for detector in ("CZT", "HPGe"):
            if (grounded / "gradcam" / f"{detector}_attributions.npz").exists():
                rows.append({"condition": f"{detector} grounded teacher", "seed": seed,
                             **attribution_summary(grounded, detector)})
        for condition in conditions:
            run = condition_dir(condition) / f"seed{seed}"
            if not (run / "gradcam" / "summary.json").exists():
                print(f"skipping {run}: run gradcam.py --run-dir on it")
                continue
            nai = load_attributions(run, "NaI")
            _, vs_czt = pair_agreement(nai, teacher, "NaI", "CZT")
            row = {"condition": condition, "seed": seed, **attribution_summary(run, "NaI"),
                   "vs_CZT_map_r": vs_czt["map_r"], "vs_CZT_unmatched_map_r": vs_czt["unmatched_map_r"],
                   "vs_CZT_overlap": vs_czt["overlap"], "vs_CZT_line_r": vs_czt["line_r"]}
            if condition != BASELINE:
                _, vs_base = pair_agreement(nai, unaligned, "NaI", "NaI")
                row.update(vs_unaligned_map_r=vs_base["map_r"], vs_unaligned_overlap=vs_base["overlap"])
            rows.append(row)

    for seed_a, seed_b in itertools.combinations(args.seeds, 2):
        _, s = pair_agreement(load_attributions(condition_dir(BASELINE) / f"seed{seed_a}", "NaI"),
                              load_attributions(condition_dir(BASELINE) / f"seed{seed_b}", "NaI"), "NaI", "NaI")
        rows.append({"condition": "unaligned across seeds", "seed": f"{seed_a}-{seed_b}",
                     "vs_unaligned_map_r": s["map_r"], "vs_unaligned_overlap": s["overlap"]})

    OUT.mkdir(exist_ok=True)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(OUT / "per_run.csv", index=False)
    shown = [m for m in METRICS if m in per_run]
    summary = per_run.groupby("condition", sort=False)[shown].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(per_run.groupby("condition", sort=False)[shown].mean().T)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
