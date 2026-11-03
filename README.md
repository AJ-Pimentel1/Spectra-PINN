# Borrowing Resolution: Cross-Detector Contrastive Alignment for Physically Grounded Plutonium–Uranium Classification

Jieru Chen and AJ Pimentel, Yale Scientific Machine Learning course project, fall 2026.

## Motivation

A gamma spectrometer records how many photons arrive at each energy. Each isotope emits gamma
rays at characteristic energies, so the positions of a spectrum's peaks identify what is
present. Detectors differ sharply in how clearly they resolve those peaks:

| Detector | Resolution | Typical use |
|---|---|---|
| NaI (sodium iodide) | broad, overlapping peaks | cheap, common in the field |
| CZT (cadmium zinc telluride) | intermediate | portable |
| HPGe (high-purity germanium) | ~30x sharper than NaI | costly, mostly in laboratories |

Telling plutonium from uranium is easy for a neural network: a 1D CNN reaches near-perfect test
accuracy, and the share of counts in one window around the Pu-239 375/414 keV lines separates
the two with a single threshold. Because accuracy is at its ceiling, this project asks *why* a
model predicts what it does:

1. Do CNNs trained on a single detector base their predictions on physically meaningful energy
   regions, and do models trained on different detectors rely on the same regions?
2. Can a NaI model be made to rely on more meaningful features, and predict with better-founded
   confidence, by aligning it during training with a model trained on a higher-resolution
   detector, while still needing only a NaI spectrum at prediction time?

## Data

Measured GODIVA fission-product spectra from a laboratory at Georgia Tech. Plutonium-239 and
uranium-235 samples were irradiated in one burst and counted repeatedly over the next three
days, plus once before irradiation. Each count was recorded on two or three detectors at once,
so we have matching spectra of the same sample at the same moment.

| | NaI | CZT | HPGe |
|---|---|---|---|
| Measurements (Pu / U) | 116 / 78 | 115 / 71 | 15 / 12 |
| Pairing | exact with CZT (shared digitizer) | exact with NaI | 25 of 27 matched to a NaI/CZT count within 30 min |

Each measurement also has augmented copies (gain drift, Poisson resampling, resolution
broadening) used for training only. The low-energy masking augmentation is not used.

The raw data live outside the repo, at `../data/GODIVA_real_FissionProduct_spectra/`.

**Preprocessing** (`data_cleaning/create_modeling_data.py`):

- Rebin every spectrum, conserving counts, onto a common 1024-bin grid over 30–2500 keV
  (2.4 keV per bin). Counts above 2500 keV are dropped because some detectors give faulty
  readings there.
- Zero everything below 170 keV for every detector. The Pu samples contain Am-241, whose
  59.5 keV peak would otherwise dominate; 170 keV is where NaI's broad Am-241 tail ends. One
  cutoff for all detectors gives every model the same 170–2500 keV input, so their features
  and attributions can be compared and aligned.
- Normalize each spectrum to unit total counts; the models take log10 of it.

Known lines above the cutoff: U-235 at 186 keV, Pu-239 at 375 and 414 keV.

## Approach

**Stage 1: single-detector baselines.** One CNN per detector (NaI, CZT, HPGe), each trained only
on its own spectra. Architecture: 4 conv blocks (kernel 7; 16/32/64/128 channels; batch norm,
ReLU, max pooling) → global average pooling → 64-unit dense layer (the feature vector *z*) →
dropout → sigmoid output for P(U). Data are split 70/15/15 by *physical count*, so all
detectors' recordings of one count land in the same split. Nadam (lr 1e-3, weight decay 1e-4),
batch 64, 50 epochs, best validation loss kept, seed 42. For each model we compute Grad-CAM++
attribution maps (which energy regions drove each prediction) and the distribution of
predicted-class confidence.

**Stage 2: cross-detector alignment.** Freeze the Stage 1 CZT encoder as a *teacher*. Train a
new NaI model on

    L = L_classification + λ · L_InfoNCE

where InfoNCE (a contrastive loss) pulls each NaI feature vector toward the teacher's feature
vector for the same physical count and away from other counts', and λ ≥ 0 sets how strongly
(λ = 0 is the Stage 1 baseline). We compare λ ∈ {0, 0.1, 0.5, 1}. HPGe, with few pairs, is an
extension.

**Stage 3: before and after.** Repeat the Stage 1 attribution and confidence analysis on the
aligned NaI models and compare with the unaligned baseline and the teacher.

**Evaluation:** share of attribution on the known lines; cross-detector agreement of
attributions on matching spectra; confidence distributions and expected calibration error
(ECE); accuracy, F1 and AUC as sanity checks; 3–5 seeds per condition.

## Repository Layout

```
data_cleaning/
  label_godiva.py              copy raw spectra into godiva_labeled/ with self-describing names
  create_modeling_data.py      build godiva_modeling_df.pkl and the energy grid
Data Exploration/
  godiva_exploration.ipynb     exploratory plots of the GODIVA data
modeling/
  model_build.py               CNN architecture and shared constants
  train.py                     data loading/oversampling helpers (and the older shared-model run)
  train_single.py              Stage 1: one CNN per detector, physical-count split
  gradcam.py                   Grad-CAM++ maps, line-share summary, confidence plots
  plot_attribution_examples.py one count across all detectors, each with its own attribution
  shuffle_test.py              shuffled-label sanity check
  checkpoints/single/          models, predictions, metrics, Grad-CAM++ outputs and figures
proposal/                      proposal_v2.tex (current); project_proposal.tex (original)
milestone/                     project_milestone.tex and its figure
archive/                       earlier PLUME/PINN problem statement and proposal
```

## Running the Pipeline

```bash
mamba activate spectra-tf
python data_cleaning/label_godiva.py          # once: organize raw spectra
python data_cleaning/create_modeling_data.py  # rebin, cut, normalize

cd modeling
python train_single.py --epochs 50            # Stage 1 models (all detectors)
python gradcam.py                             # attributions + summary.json
python plot_attribution_examples.py           # per-count figures (optional --count-id)
```

Outputs go to `modeling/checkpoints/single/` and `modeling/checkpoints/single/gradcam/`.

## Environment Setup

Dependencies are managed with conda/mamba via `environment.yml` in the repo root.

On Apple-silicon Macs the environment must be native arm64; an Intel Python under Rosetta
imports TensorFlow but hangs on its first op.

```bash
CONDA_SUBDIR=osx-arm64 mamba env create -f environment.yml
mamba activate spectra-tf
echo "subdir: osx-arm64" > "$CONDA_PREFIX/.condarc"   # keep later installs arm64
```

If `environment.yml` changes later, update the existing environment instead of recreating it:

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

Stage 1 complete (one seed). NaI and CZT classify every test count correctly with saturated
confidence; HPGe (27 measurements) misclassifies its one uranium test count and is treated as
exploratory. Most attribution lies away from the known lines (74% NaI, 86% CZT), and on the same
physical count the three detectors' models rely on largely different energy regions. Next:
multiple seeds, the cross-detector agreement measure, then Stage 2.

## Project History

The project began as a physics-informed neural network (PINN) for isotope quantification on
synthetic GADRAS/PLUME spectra, then moved to classifying material, pre/post burst and time
since burst on the real GODIVA data. Pu/U classification turned out to be trivial, so the focus
shifted to whether the models' explanations are physically grounded and whether cross-detector
alignment improves them. The repo name dates from the first scope. Earlier documents are in
`archive/` and `proposal/project_proposal.tex`.
