# Borrowing Resolution: Cross-Detector Alignment and Attribution Priors for Plutonium–Uranium Classification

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
2. Can a NaI model be made to rely on more meaningful features by aligning it during training
   with a model trained on a higher-resolution detector, while still needing only a NaI
   spectrum at prediction time?
3. Can physics be imposed directly on the explanation, PINN-style, by penalizing attribution
   outside the energy regions known to distinguish Pu from U?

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

All conditions use the same CNN, the same physical-count split (fixed at seed 42) and 3 training
seeds (42, 43, 44).

**Stage 1: single-detector baselines.** One CNN per detector (NaI, CZT, HPGe), each trained only
on its own spectra. Architecture: 4 conv blocks (kernel 7; 16/32/64/128 channels; batch norm,
ReLU, max pooling) → global average pooling → 64-unit dense layer (the feature vector *z*) →
dropout → sigmoid output for P(U). Data are split 70/15/15 by *physical count*, so all
detectors' recordings of one count land in the same split (138/29/29 counts). Nadam (lr 1e-3,
weight decay 1e-4), batch 64, 50 epochs, best validation loss kept. For each model we compute
Grad-CAM++ attribution maps (which energy regions drove each prediction) and compare them
across detectors on the same physical count.

**Stage 2: cross-detector alignment.** Freeze the Stage 1 CZT and HPGe encoders as *teachers*
and train a new NaI model on

    L = L_cls + λ_C · L_InfoNCE^CZT + λ_H · L_InfoNCE^HPGe

InfoNCE pulls each NaI feature vector toward the teacher's feature vector for the same physical
count and away from other counts'. A pair indicator m^T drops counts that have no recording on
detector T (all counts match CZT, only 16 training counts match HPGe). Sweep
λ_C ∈ {0, 0.1, 0.5, 1} with λ_H = 0 or λ_H = λ_C; λ_C = λ_H = 0.5 is used downstream.

**Stage 3: attribution prior.** Penalize the NaI model for plain Grad-CAM attribution (true class,
last conv layer) outside the *known regions*: windows around the U-235 (186, 205 keV) and
Pu-239 (203, 345, 375, 393, 414 keV) lines, and the 1500–2500 keV fission-product band.

    L = L_cls + λ_attr · (share of Grad-CAM attribution outside the known regions)

Training differentiates through the Grad-CAM map (a gradient of a gradient); plain Grad-CAM is
used because Grad-CAM++ is costlier and less stable to back-propagate through. Evaluation still
uses Grad-CAM++. Sweep λ_attr ∈ {0, 0.1, 1, 10}, plus a hard-constraint reference that masks the
input outside the known regions.

**Stage 4: grounded teachers + alignment + prior.** The Stage 1 teachers are not grounded
themselves, so first train CZT and HPGe teachers with the Stage 3 prior (λ_attr = 1, each with
its own line windows), then train NaI with InfoNCE to those grounded teachers plus its own prior
(λ_C = λ_H = 0.5, λ_attr = 1). Controls: the same with the Stage 1 teachers, and grounded
teachers without the prior (λ_attr = 0).

**Evaluation:** accuracy, AUC and expected calibration error (ECE); the share of Grad-CAM++
attribution outside the known regions; attribution shared with a teacher on the same count
(sum of the cell-wise minimum of the two maps, 1 = identical); feature alignment (top-1
retrieval of each count's own teacher feature among all test counts); and a transplant test
that swaps an energy region in from a spectrum of the other material and counts how many
predictions flip, compared with same-width blocks outside the known regions.
## Repository Layout

```
data_cleaning/
  label_godiva.py              copy raw spectra into godiva_labeled/ with self-describing names
  create_modeling_data.py      build godiva_modeling_df.pkl and the energy grid
Data Exploration/
  godiva_exploration.ipynb     exploratory plots of the GODIVA data
modeling/
  model_build.py               CNN architecture, input-mask layer, shared constants
  train.py                     data loading/oversampling helpers (and the older shared-model run)
  train_single.py              Stage 1: one CNN per detector, physical-count split, --seed
  train_aligned.py             Stage 2: NaI + masked InfoNCE to frozen teachers, lambda sweep
  train_attribution.py         Stage 3: NaI + Grad-CAM attribution prior (--detector CZT/HPGe
                               trains grounded teachers; --hard-mask the input-mask reference)
  train_combined.py            Stage 4: InfoNCE + prior; --teacher-dir for grounded teachers
  gradcam.py                   Grad-CAM++ maps, line-share summary, known regions (allowed_region)
  agreement.py                 cross-detector agreement of attribution maps on matched counts
  summarize_seeds.py           Stage 1 metrics over seeds
  stage3_compare.py            all NaI conditions: accuracy, ECE, attribution shares, agreement
  retrieval_eval.py            feature alignment (retrieval) of every NaI run
  deletion_test.py             transplant test: which regions the predictions depend on
  make_v2_figures.py           figures for the final slides (final_slides_v2.tex)
  make_final_figures.py        figures for the first draft of the slides (final_slides.tex)
  plot_attribution_examples.py one count across all detectors, each with its own attribution
  plot_matched_count.py        one count's spectra on all three detectors
  shuffle_test.py              shuffled-label sanity check
  checkpoints/                 (git-ignored) models, predictions, metrics, attributions:
    single/seed{s}/              Stage 1
    aligned/lamC.._lamH../       Stage 2
    attr_prior/lam../, hardmask/ Stage 3
    grounded_teachers/lam1/      grounded CZT and HPGe teachers
    combined/lamC.._lamH.._attr..[_grounded]/   Stage 4
    stage3/                      cross-condition summaries (summary.csv, deletion_*, retrieval_*)
proposal/                      proposal_v2.tex (current); project_proposal.tex (original)
milestone/                     milestone report and slides
final report/slides/           final_slides_v2.tex (final presentation); final_slides.tex (first draft)
archive/                       earlier PLUME/PINN problem statement and proposal
```
## Running the Pipeline

```bash
mamba activate spectra-tf
python data_cleaning/label_godiva.py          # once: organize raw spectra
python data_cleaning/create_modeling_data.py  # rebin, cut, normalize

cd modeling
SEEDS="42 43 44"

# Stage 1: per-detector baselines, attributions, agreement
for s in $SEEDS; do python train_single.py --seed $s; python gradcam.py --seed $s; done
python summarize_seeds.py --seeds $SEEDS
python agreement.py --seeds $SEEDS

# Stage 2: alignment sweep (CZT only, then CZT + HPGe)
python train_aligned.py --seeds $SEEDS --lambdas 0 0.1 0.5 1 --teachers CZT
python train_aligned.py --seeds $SEEDS --lambdas 0.1 0.5 1 --teachers CZT HPGe

# Stage 3: attribution prior and the hard-mask reference
python train_attribution.py --seeds $SEEDS --lambdas 0 0.1 1 10
python train_attribution.py --seeds $SEEDS --hard-mask

# Stage 4: grounded teachers, then NaI aligned to them with its own prior
python train_attribution.py --seeds $SEEDS --lambdas 1 --detector CZT
python train_attribution.py --seeds $SEEDS --lambdas 1 --detector HPGe
for s in $SEEDS; do python gradcam.py --run-dir checkpoints/grounded_teachers/lam1/seed$s; done
python train_combined.py --seeds $SEEDS                    # Stage 1 teachers, lambda_attr 0.1 1 10
python train_combined.py --seeds $SEEDS --lambda-attr 0 1 \
    --teacher-dir "checkpoints/grounded_teachers/lam1/seed{seed}"

# Grad-CAM++ on every NaI run, then the comparisons
for d in checkpoints/{aligned,attr_prior,combined}/*/seed*; do python gradcam.py --run-dir "$d"; done
python stage3_compare.py --seeds $SEEDS
python retrieval_eval.py --seeds $SEEDS
python deletion_test.py --seeds $SEEDS

# Figures for the final slides
python make_v2_figures.py
```

`train_aligned.py`, `train_attribution.py` and `train_combined.py` each accept `--epochs 2
--out-dir <tmp>` for a quick smoke test.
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

All four stages are complete (3 seeds each); the final presentation is
`final report/slides/final_slides_v2.pdf`. NaI test set, mean over seeds; accuracy and AUC are
1.000 for every NaI model. "Outside" is the share of Grad-CAM++ attribution outside the known
regions; "Shared" is attribution in common with the grounded CZT teacher.

| Model | ECE | Outside | Shared |
|---|---|---|---|
| NaI baseline | 0.000 | 0.54 | 0.20 |
| Stage 2: aligned (λ_C = λ_H = 0.5) | 0.003 | 0.50 | 0.33 |
| Stage 3: prior (λ_attr = 1) | 0.008 | 0.05 | 0.54 |
| Stage 4: Stage 1 teachers + prior | 0.003 | 0.14 | 0.54 |
| Stage 4: grounded teachers, no prior | 0.004 | 0.47 | 0.33 |
| **Stage 4: grounded teachers + prior** | 0.016 | **0.11** | **0.56** |
| CZT teacher (Stage 1 / grounded) | 0.017 / 0.047 | 0.63 / 0.03 | — |

- **Stage 1:** NaI and CZT are near-perfect; HPGe (27 measurements, 4 test spectra) is
  exploratory. Identical CNNs attend to different energies, and NaI–CZT attribution agreement
  is no higher on the same count than on other counts of the same material.
- **Stage 2:** alignment works on the features (CZT top-1 retrieval 0.05 → 0.23) but not on the
  explanations: attribution moves off the Pu lines toward the fission-product band.
- **Stage 3:** the prior moves attribution onto the known regions at no cost in accuracy, and
  those regions become causal in the transplant test (swapping a block elsewhere flips 3–8% of
  predictions instead of 43%). The hard mask alone does not concentrate Grad-CAM++ attribution.
- **Stage 4:** aligning to grounded teachers without the prior leaves NaI ungrounded; alignment
  transfers features, not explanations. With the prior, grounded teachers give the most grounded
  combined model, closest to the grounded teacher, at slightly worse calibration.
- **Known issue:** the grounded HPGe teacher is unreliable (accuracy 0.67): with 4 validation
  spectra, the kept checkpoint is often an early epoch.

## Project History

The project began as a physics-informed neural network (PINN) for isotope quantification on
synthetic GADRAS/PLUME spectra, then moved to classifying material, pre/post burst and time
since burst on the real GODIVA data. Pu/U classification turned out to be trivial, so the focus
shifted to whether the models' explanations are physically grounded, whether cross-detector
alignment improves them, and whether an attribution prior can impose the physics directly.
The repo name dates from the first scope. Earlier documents are in `archive/` and
`proposal/project_proposal.tex`.
