# Spectra-PINN

Physics-informed machine learning for isotope identification and
quantification from gamma-ray spectra, applied to post-detonation
nuclear forensics.

## Motivation

After a nuclear detonation, the fissile material (plutonium or highly
enriched uranium) splits into a wide range of fission-product isotopes
whose gamma-ray signatures evolve over time as the radioactive plume
disperses. Rapidly and reliably identifying which isotopes are present
in a measured spectrum, and in what relative abundance, is a core need
in nuclear forensics and emergency response, and is difficult to do by
hand across the range of detectors, distances, and decay times a field
measurement could involve.

## Problem Statement

Given an observed gamma-ray spectrum (energy vs. counts), determine
which isotopes are present and in what quantity/concentration they
contributed to that spectrum. Each observed spectrum is treated as a
combination of per-isotope reference spectra, scaled by each isotope's
count-rate contribution, and distorted by detector- and
environment-driven effects (gain drift, low-energy cutoff, Poisson
noise, resolution loss). The model's target is a per-isotope quantity
vector, not a single class label. A binary plutonium-vs-uranium call is
a downstream summary of this finer-grained output, not the end goal.

## Data

- **PLUME (synthetic):** GADRAS-simulated gamma spectra for plutonium
  and U-235 fission-yield detonations, sampled at 20 downwind
  distances, 33 times post-event (6-36h, plus 72h/96h), and 10
  source-to-detector distances, across three detector types (NaI,
  CZT, HPGe). Each base spectrum has four augmentation families (gain
  shift, low-energy masking, Poisson noise, resolution degradation) to
  emulate real detector imperfections. Ground-truth isotope
  composition is provided in an accompanying CSV.
- **Single-isotope calibration spectra (real, measured):** Check-source
  spectra (Cs-137, Co-60, Ba-133, Eu-152, Na-22, Ra-226, U3O8, and
  multi-isotope mixes) collected on NaI, CZT, and HPGe detectors at
  Georgia Tech and UT Austin. Used as real per-isotope reference
  spectra and for validating detector response modeling.
- **GODIVA (real, measured fission products):** Measured Pu and U
  fission-product spectra from the GODIVA critical assembly, across
  NaI, CZT, and HPGe detectors, at multiple standoff distances and
  post-irradiation-examination (PIE) time points. This is the closest
  available real-world analog to the synthetic PLUME scenarios and the
  intended target for eventual generalization from simulated to real
  data.

## Approach

The intended modeling direction is a physics-informed neural network
(PINN): a model that predicts per-isotope abundances from a spectrum
while being constrained by the known physics of gamma emission and
decay (e.g., characteristic line energies/intensities, detector
resolution, and radioactive decay behavior), rather than learning
purely from data. Model architecture and training details are still
being worked out and will be documented here as they're decided.

## Environment Setup

Dependencies are managed with conda/mamba via `environment.yml` in the
repo root.

On Apple-silicon Macs the environment must be native arm64; an Intel
Python under Rosetta imports TensorFlow but hangs on its first op.

```bash
CONDA_SUBDIR=osx-arm64 mamba env create -f environment.yml
mamba activate spectra-tf
echo "subdir: osx-arm64" > "$CONDA_PREFIX/.condarc"   # keep later installs arm64
```

If `environment.yml` changes later (new dependency added), update your
existing environment instead of recreating it:

```bash
mamba env update -f environment.yml --prune
```

## Key Dates

| Milestone | Date |
|---|---|
| Project proposal | October 6, 2026 |
| Milestone report | November 3, 2026 |
| Final presentation | December 10, 2026 |
| Final report | December 13, 2026 |

## Status

Early stage: problem statement drafted, datasets identified, modeling
approach not yet implemented.
