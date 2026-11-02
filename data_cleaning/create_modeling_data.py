"""This file creates a single clean dataframe of the GODIVA measurements, for descriptive
statistics and as the starting point for modeling. Each row is one spectrum file, with the
labels of the fissile product (Np, U, Pu, plus background and Cs-137 calibration spectra),
pre or post burst, count length in minutes, distance from detector, detector type
(HPGe, NaI, or CZT), time since burst (in hours, bucketed by <6hr, 6-24hr, 24-72hr),
augmentation type (base, gain, mask, poisson, resolution), and the spectrum itself.

Input: godiva_labeled/, written by label_godiva.py. Every label is encoded in the path:

    {mat}_{phase}_{det}_s{SS}/{aug}/{mat}_{phase}_{det}_s{SS}_n{NN}_d{D}cm_c{C}min_t{T}h_{aug}.txt
    e.g. Pu_post_NaI_s12/gain/Pu_post_NaI_s12_n05_d40cm_c30.0min_t+04.12h_gain03.txt

Each .txt file has two tab-separated columns: energy (keV), counts. The detectors have
different channel layouts, so every spectrum is rebinned onto one common energy grid
(conserving counts), zeroed below one common cutoff that removes the Am-241 region,
and then normalized to unit total counts.

Output (next to godiva_labeled/):
    godiva_modeling_df.pkl        the dataframe; load with pd.read_pickle
    godiva_energy_grid_kev.npy    bin centers of the common grid, one per spectrum element

Usage:
    python create_modeling_data.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Paths
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT.parent / "data" / "GODIVA_real_FissionProduct_spectra"
LABELED_ROOT = DATA_ROOT / "godiva_labeled"
LABELS_CSV = LABELED_ROOT / "labels.csv"  # reference copy of the labels, used to check parse_filename
OUTPUT_DF = DATA_ROOT / "godiva_modeling_df.pkl"
OUTPUT_GRID = DATA_ROOT / "godiva_energy_grid_kev.npy"

#labels 
MATERIALS = ["Pu", "U", "Np"]          # fissile classes the model predicts
HELD_OUT_MATERIALS = ["BG", "Cs137"]   # kept in the dataframe, flagged trainable=False, just the background and calibration for the detectors.
PHASES = ["pre", "post"]
DETECTORS = ["NaI", "CZT", "HPGe"]
AUGMENTATIONS = ["base", "gain", "mask", "poisson", "resolution"]
TIME_BINS = [(0, 6, "<6h"), (6, 24, "6-24h"), (24, 72, "24-72h")]  # hours, [lo, hi)
TIME_BIN_NAMES = [name for _, _, name in TIME_BINS]

# we need to create a common energy grid for all detectors, so we can train a single model on all of them.
# The grid should be linear, because the detectors are linear, and it should cover the range of all detectors.
# The NaI detector starts at ~28 keV and the CZT detector ends at ~2839 keV. The grid stops at
# 2500 keV: per our collaborator, some detectors give faulty readings above that, so everything
# above 2500 keV is dropped.
ENERGY_MIN_KEV = 30.0
ENERGY_MAX_KEV = 2500.0
N_ENERGY_BINS = 1024
LOG_SPACED_GRID = False

# Pu samples carry Am-241, whose 59.5 keV line produces huge low-energy spikes. Every spectrum is
# zeroed below one common cutoff and the remaining bins are renormalized, so all detectors cover
# the same energy range (MIN_KEV to ENERGY_MAX_KEV) and their features can be aligned. The cutoff
# is set by NaI, the detector whose Am-241 tail reaches highest (it ends near 170 keV; CZT's ends
# near 121 keV and HPGe's near 64 keV). This removes the Pu-239 129 keV line and the Pu/U x-rays.
MIN_KEV = 170.0
DETECTOR_MIN_KEV = {detector: MIN_KEV for detector in DETECTORS}

FILENAME_PATTERN = re.compile(
    r"^(?P<material>[A-Za-z0-9]+)_(?P<phase>pre|post)_(?P<detector>NaI|CZT|HPGe)"
    r"_s(?P<session>\d+)_n(?P<meas_idx>\d+)_d(?P<distance>NA|\d+cm)"
    r"_c(?P<count_len_min>[\d.]+)min_t(?P<t_mid_h>[+-][\d.]+)h"
    r"_(?P<augmentation>base|gain|mask|poisson|resolution)(?P<replicate>\d+)?$"
)


def list_spectrum_files(root):
    """Return a sorted list of every spectrum .txt Path under `root`."""
    spectrum_files = sorted(root.glob("*/*/*.txt"))
    return spectrum_files


def parse_filename(path):
    """Read every label out of one standardized filename.

    Returns a dict with: material, phase, detector, session, meas_idx, distance_cm
    (None for "dNA"), count_len_min, t_mid_h (negative before the burst),
    augmentation, replicate (None for base).
    """
    match = FILENAME_PATTERN.match(path.stem)
    if match is None:
        raise ValueError(f"filename does not follow the standard format: {path.name}")
    fields = match.groupdict()

    labels = {
        "material": fields["material"],
        "phase": fields["phase"],
        "detector": fields["detector"],
        "session": int(fields["session"]),
        "meas_idx": int(fields["meas_idx"]),
        "distance_cm": None if fields["distance"] == "NA" else int(fields["distance"][:-2]),
        "count_len_min": float(fields["count_len_min"]),
        "t_mid_h": float(fields["t_mid_h"]),
        "augmentation": fields["augmentation"],
        "replicate": int(fields["replicate"]) if fields["replicate"] else None,
    }
    return labels


def time_to_bin(t_mid_h, phase):
    """Map a post-burst time to its TIME_BINS name; None for pre-burst spectra."""
    if phase != "post":
        return None
    for lo, hi, name in TIME_BINS:
        if lo <= t_mid_h < hi:
            return name
    raise ValueError(f"post-burst time {t_mid_h:.2f} h falls outside the defined bins")


def load_spectrum(path):
    """Load one two-column spectrum file as (energy_kev, counts) arrays."""
    raw = pd.read_csv(path, sep="\t", header=None).to_numpy(dtype=np.float64)
    energy_kev = raw[:, 0]
    counts = raw[:, 1]
    return energy_kev, counts


def make_energy_grid():
    """Bin edges of the common energy grid, shape (N_ENERGY_BINS + 1,)."""
    if LOG_SPACED_GRID:
        grid_edges_kev = np.geomspace(ENERGY_MIN_KEV, ENERGY_MAX_KEV, N_ENERGY_BINS + 1)
    else:
        grid_edges_kev = np.linspace(ENERGY_MIN_KEV, ENERGY_MAX_KEV, N_ENERGY_BINS + 1)
    return grid_edges_kev


def rebin_to_common_grid(energy_kev, counts, grid_edges_kev):
    """Redistribute counts from a detector's native channels onto the common grid.

    Each native channel is treated as a bin centered on its energy, with edges halfway
    to its neighbors and counts spread uniformly across it. Interpolating the
    cumulative count curve at the grid edges then conserves counts inside the grid.
    """
    midpoints = (energy_kev[:-1] + energy_kev[1:]) / 2
    channel_edges = np.concatenate([
        [2 * energy_kev[0] - midpoints[0]],
        midpoints,
        [2 * energy_kev[-1] - midpoints[-1]],
    ])
    cumulative_counts = np.concatenate([[0.0], np.cumsum(counts)])
    rebinned_counts = np.diff(np.interp(grid_edges_kev, channel_edges, cumulative_counts))
    return rebinned_counts


def apply_low_energy_cutoff(counts, grid_edges_kev, detector):
    """Zero every grid bin that starts below the cutoff (MIN_KEV, the same for every detector)."""
    cut_counts = counts.copy()
    cut_counts[grid_edges_kev[:-1] < DETECTOR_MIN_KEV[detector]] = 0.0
    return cut_counts


def normalize_spectrum(counts):
    """Scale a spectrum to unit total counts, so count length and distance don't leak
    in through overall intensity. An all-zero spectrum is returned unchanged."""
    total_counts = counts.sum()
    normalized_counts = counts / total_counts if total_counts > 0 else counts
    return normalized_counts


def build_dataframe(spectrum_files, grid_edges_kev):
    """One row per spectrum file: all labels, count totals, and the processed spectrum.

    Columns: path, material, phase, detector, session, meas_idx, distance_cm,
    count_len_min, t_mid_h, time_bin, augmentation, replicate, trainable,
    total_counts (whole native spectrum), grid_counts (counts kept on the common grid after
    the detector's low-energy cutoff), count_rate_cps, spectrum (float32 array of length
    N_ENERGY_BINS, zero below the cutoff, sums to 1).
    """
    records = []
    for path in tqdm(spectrum_files, desc="loading spectra"):
        labels = parse_filename(path)
        energy_kev, counts = load_spectrum(path)
        rebinned_counts = rebin_to_common_grid(energy_kev, counts, grid_edges_kev)
        rebinned_counts = apply_low_energy_cutoff(rebinned_counts, grid_edges_kev, labels["detector"])
        spectrum = normalize_spectrum(rebinned_counts).astype(np.float32)
        total_counts = counts.sum()

        record = {
            "path": str(path.relative_to(LABELED_ROOT)),
            **labels,
            "time_bin": time_to_bin(labels["t_mid_h"], labels["phase"]),
            "trainable": labels["material"] in MATERIALS,
            "total_counts": total_counts,
            "grid_counts": rebinned_counts.sum(),
            "count_rate_cps": total_counts / (labels["count_len_min"] * 60),
            "spectrum": spectrum,
        }
        records.append(record)

    df = pd.DataFrame(records)
    df["distance_cm"] = df["distance_cm"].astype("Int64")
    df["replicate"] = df["replicate"].astype("Int64")
    for col, categories in [("material", MATERIALS + HELD_OUT_MATERIALS), ("phase", PHASES),
                            ("detector", DETECTORS), ("augmentation", AUGMENTATIONS),
                            ("time_bin", TIME_BIN_NAMES)]:
        df[col] = pd.Categorical(df[col], categories=categories)
    return df


def encode_labels(df):
    """Add integer targets for the three tasks plus a detector id.

    -1 (or NaN for time) marks a task that doesn't apply to that row:
        y_material   index into MATERIALS (-1 for BG / Cs137)
        y_phase      index into PHASES
        y_time_h     log of hours since burst (NaN for pre-burst)
        y_time_bin   index into TIME_BIN_NAMES (-1 for pre-burst)
        detector_id  index into DETECTORS
    """
    df = df.copy()
    df["y_material"] = df["material"].map({m: i for i, m in enumerate(MATERIALS)}).astype(float).fillna(-1).astype(int)
    df["y_phase"] = df["phase"].cat.codes
    df["y_time_h"] = np.log(df["t_mid_h"].where(df["phase"] == "post"))
    df["y_time_bin"] = df["time_bin"].cat.codes  # -1 where time_bin is missing
    df["detector_id"] = df["detector"].cat.codes
    return df


def check_against_labels_csv(df):
    """Make sure labels parsed from filenames agree with label_godiva.py's labels.csv."""
    reference = pd.read_csv(LABELS_CSV).rename(columns={"file": "path"}).set_index("path")
    if set(reference.index) != set(df["path"]):
        raise ValueError("files on disk don't match labels.csv; rerun label_godiva.py")
    parsed = df.set_index("path").loc[reference.index]
    for col in ["material", "phase", "detector", "session", "meas_idx", "augmentation", "trainable"]:
        if not (parsed[col].astype(str) == reference[col].astype(str)).all():
            raise ValueError(f"column {col!r} parsed from filenames disagrees with labels.csv")
    for col in ["t_mid_h", "count_len_min"]:
        # filenames round to 2 and 1 decimals
        if not np.allclose(parsed[col], reference[col], atol=0.051):
            raise ValueError(f"column {col!r} parsed from filenames disagrees with labels.csv")


def main():
    spectrum_files = list_spectrum_files(LABELED_ROOT)
    grid_edges_kev = make_energy_grid()
    df = encode_labels(build_dataframe(spectrum_files, grid_edges_kev))
    check_against_labels_csv(df)

    df.to_pickle(OUTPUT_DF)
    np.save(OUTPUT_GRID, (grid_edges_kev[:-1] + grid_edges_kev[1:]) / 2)

    base = df[df["augmentation"] == "base"]
    print(f"\n{len(df)} spectra ({len(base)} base) x {N_ENERGY_BINS} energy bins "
          f"[{ENERGY_MIN_KEV:g}-{ENERGY_MAX_KEV:g} keV]")
    print(f"saved {OUTPUT_DF}\nsaved {OUTPUT_GRID}")
    print("\nbase spectra by material / phase / detector:")
    print(pd.crosstab([base["material"], base["phase"]], base["detector"]).to_string())
    print("\npost-burst base spectra by time bin:")
    post = base[base["phase"] == "post"]
    print(pd.crosstab(post["material"], post["time_bin"]).to_string())
    print(f"\nlow-energy cutoff, all detectors: {MIN_KEV:g} keV")
    print("fraction of counts kept on the common grid after the cutoff, by detector:")
    print((base["grid_counts"] / base["total_counts"]).groupby(base["detector"], observed=True)
          .describe()[["min", "50%", "max"]].round(3).to_string())
    return df


if __name__ == "__main__":
    main()
