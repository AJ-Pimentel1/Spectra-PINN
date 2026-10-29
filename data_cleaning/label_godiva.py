"""Copy the GODIVA spectra into godiva_labeled/ under standardized, self-describing names.

Reads GODIVA_measurement_timing.xlsx (NaI, CZT, HPGe tabs) and, for every listed
measurement, copies its base spectrum and all augmentations into:

    godiva_labeled/{mat}_{phase}_{det}_s{SS}/{aug}/
        {mat}_{phase}_{det}_s{SS}_n{NN}_d{D}cm_c{C}min_t{T}h_{aug}.txt

    mat    Pu | U | Np | BG | Cs137
    phase  pre | post                 (relative to the burst)
    det    NaI | CZT | HPGe
    s{SS}  counting session, numbered chronologically; shared across detectors,
           so it is the key to split on (all counts in a session are correlated)
    n{NN}  measurement index within the session, in time order
    d{D}   source-to-detector distance in cm from the workbook (dNA if not logged)
    c{C}   count length in minutes, one decimal
    t{T}   post-burst time at the count midpoint in hours, signed (negative = pre)
    aug    base | gain01..10 | mask01..10 | poisson01..10 | resolution01..10

e.g. Pu_post_NaI_s12/gain/Pu_post_NaI_s12_n05_d40cm_c30.0min_t+04.12h_gain03.txt

Alongside the copies it writes labels.csv, one row per output file, holding the same
fields plus the original folder and filename for traceability.

Cleaning applied:
  - HPGe "2of2" files are dropped (byte-identical duplicates of "1of2").
  - Background and Cs-137 calibration spectra are copied but marked trainable=False.
  - Measurements whose base file is missing keep their augmentations (base_missing=True).

Usage (from the Spectra-PINN repo root):
    python data_cleaning/label_godiva.py [--src DIR] [--overwrite]
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

DETECTORS = ["NaI", "CZT", "HPGe"]
# augmentation folder -> suffix used in the source filenames
AUG_SUFFIX = {"gain": "gain", "mask": "mask", "poisson": "poss", "resolution": "res"}
N_REPLICATES = 10
MATERIAL_CODE = {"Pu-239": "Pu", "U-235": "U", "Np-237": "Np", "Background": "BG", "Cs-137": "Cs137"}
TRAINABLE = {"Pu", "U", "Np"}
DISTANCE_CM = {"9 in": 23, "40 cm": 40, "43 cm": 43, "1 m": 100}
# post-burst time bins in hours, [lo, hi)
TIME_BINS = [(0, 6, "<6h"), (6, 24, "6-24h"), (24, 72, "24-72h")]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO_ROOT.parent / "data" / "GODIVA_real_FissionProduct_spectra"


def time_bin(t_h):
    for lo, hi, name in TIME_BINS:
        if lo <= t_h < hi:
            return name
    raise ValueError(f"post-burst time {t_h:.2f} h falls outside the defined bins")


def hpge_filename_distance(fname):
    """HPGe filenames carry their own standoff (e.g. '_36cm_'), which can differ from
    the workbook's Distance column. Returns cm as int, or None if not in the name."""
    m = re.search(r"_(\d+)cm_", fname)
    return int(m.group(1)) if m else None


def load_timing(xlsx):
    frames = []
    for det in DETECTORS:
        df = pd.read_excel(xlsx, sheet_name=det)
        df["detector"] = det
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["Distance"] = df["Distance"].str.strip()
    df["File name"] = df["File name"].str.strip()
    df = df[~((df["detector"] == "HPGe") & df["File name"].str.contains("_2of2"))].copy()

    df["mat"] = df["Material"].map(MATERIAL_CODE)
    df["phase"] = df["Phase"].str.lower()
    df["distance_cm"] = df["Distance"].map(DISTANCE_CM).astype("Int64")
    unknown = df.loc[df["Distance"].notna() & df["distance_cm"].isna(), "Distance"].unique()
    if len(unknown):
        raise ValueError(f"no cm mapping for distances {unknown}")

    # a session is one sample-folder name minus its detector suffix, e.g. Godiva_Pu_PIE_mon_2min
    df["session_key"] = df.apply(lambda r: r["Sample folder"].removesuffix("_" + r["detector"]), axis=1)
    order = df.groupby("session_key")["Start (clock)"].min().sort_values().index
    df["session"] = df["session_key"].map({k: i + 1 for i, k in enumerate(order)})
    df = df.sort_values(["session", "detector", "Start (clock)", "#"])
    df["meas_idx"] = df.groupby(["session", "detector"]).cumcount() + 1
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="folder holding godiva_calibrated/ and GODIVA_measurement_timing.xlsx")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing godiva_labeled/")
    args = ap.parse_args()

    in_root = args.src / "godiva_calibrated"
    out_root = args.src / "godiva_labeled"
    if out_root.exists():
        if not args.overwrite:
            sys.exit(f"{out_root} already exists; pass --overwrite to rebuild it")
        shutil.rmtree(out_root)

    timing = load_timing(args.src / "GODIVA_measurement_timing.xlsx")

    rows, missing, used = [], [], set()
    for _, r in timing.iterrows():
        folder, fname = r["Sample folder"], r["File name"]
        stem = fname[: -len(".txt")]  # source stem as the augmentations spell it
        t_mid = float(r["Post-burst @ midpoint (h)"])
        count_min = float(r["Count length (min)"])
        dist = r["distance_cm"]

        out_folder = f"{r['mat']}_{r['phase']}_{r['detector']}_s{r['session']:02d}"
        out_stem = (f"{out_folder}_n{r['meas_idx']:02d}"
                    f"_d{'NA' if pd.isna(dist) else f'{dist}cm'}"
                    f"_c{count_min:.1f}min_t{t_mid:+06.2f}h")

        label = {
            "material": r["mat"],
            "phase": r["phase"],
            "detector": r["detector"],
            "session": r["session"],
            "meas_idx": r["meas_idx"],
            "distance_cm": dist,
            "hpge_filename_distance_cm": hpge_filename_distance(fname) if r["detector"] == "HPGe" else None,
            "count_len_min": count_min,
            "t_mid_h": t_mid,
            # time labels only exist after the burst
            "time_since_burst_h": t_mid if r["phase"] == "post" else None,
            "time_bin": time_bin(t_mid) if r["phase"] == "post" else None,
            # all augmentations of one measurement share a group, so splits never separate them
            "group_id": out_stem,
            "trainable": r["mat"] in TRAINABLE,
            "notes": r["Notes"] if isinstance(r["Notes"], str) else None,
            "source_folder": folder,
            "source_file": fname,
        }

        sources = [("base", None, in_root / folder / "base" / fname, "base")]
        for aug, suffix in AUG_SUFFIX.items():
            for k in range(1, N_REPLICATES + 1):
                sources.append((aug, k, in_root / folder / aug / f"{stem}_{suffix}_{k}.txt", f"{aug}{k:02d}"))

        base_missing = not sources[0][2].exists()
        for aug, k, src, aug_tag in sources:
            if not src.exists():
                missing.append(src.relative_to(in_root))
                continue
            dst = out_root / out_folder / aug / f"{out_stem}_{aug_tag}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            used.add(src)
            rows.append({"file": str(dst.relative_to(out_root)), "augmentation": aug,
                         "replicate": k, "base_missing": base_missing, **label})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_root / "labels.csv", index=False)

    sessions = (timing.groupby("session")
                .agg(session_key=("session_key", "first"), campaign=("Campaign", "first"),
                     material=("mat", "first"), phase=("phase", "first"),
                     detectors=("detector", lambda s: "/".join(sorted(s.unique()))),
                     n_measurements=("meas_idx", "size")))
    sessions.to_csv(out_root / "sessions.csv")

    # anything in the source tree we neither copied nor deliberately dropped
    unaccounted = [p.relative_to(in_root) for p in in_root.rglob("*.txt")
                   if p not in used and "_2of2" not in p.name]

    print(f"wrote {len(manifest)} files + labels.csv + sessions.csv to {out_root}")
    print(manifest.groupby(["detector", "augmentation"]).size().unstack().to_string())
    print(f"\nmeasurements: {manifest['group_id'].nunique()} "
          f"(trainable {manifest.loc[manifest.trainable, 'group_id'].nunique()})")
    print(f"\nsessions:\n{sessions.to_string()}")
    print(f"\nlisted in workbook but missing on disk: {len(missing)}")
    for p in missing:
        print(f"  {p}")
    print(f"on disk but not in workbook: {len(unaccounted)}")
    for p in unaccounted:
        print(f"  {p}")


if __name__ == "__main__":
    main()
