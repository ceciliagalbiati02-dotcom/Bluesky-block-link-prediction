# Code and analysis notebooks — Directed Block Prediction on Bluesky

This repository accompanies the paper:

> Cecilia Galbiati, Carlo Bono, Carlo Piccardi, and Francesco Pierri. 2027. “Who’s Blocking Whom? Candidate Generation and Block Prediction on Bluesky.” AAAI Conference on Artificial Intelligence (AAAI 2027), Artificial Intelligence for Social Impact Track. Preprint: https://arxiv.org/abs/2609.04923

It contains the analysis, feature-engineering, and modeling notebooks used to produce the paper’s tables and figures.

**Raw and processed data are not included in this repository.** The exact historical
block and interaction snapshot used in the experiments is not publicly redistributed
because bulk user-to-user block records expose relationships between specific accounts.
The data may be made available by the data holders to researchers upon reasonable
request, subject to the applicable access, privacy, and redistribution constraints.
Although Bluesky activity is observable through the public Firehose, reproducing the
reported numerical results requires the same historical snapshot and preprocessing
choices used in this study; a newly collected or different public snapshot would not
produce the identical candidate sets, labels, and results.

## Repository structure

### `settings/` — one folder per paper Setting (A–G)

| Folder | Paper Setting | Notes |
|---|---|---|
| `A_historical_direct_interaction/` | **A** | Historical u→v interaction, same-day negatives, ungrouped 1:10 |
| `A_historical_direct_interaction/model_screening/` | — | Model-family screening on Setting A (Table 2): heuristics, LR, decision tree, MLP, LightGBM, LightGBM+graph embeddings, multi-relational GNN |
| `A_historical_direct_interaction/window_selection_W14/` | — | Setting A re-run with history window W=14, used to select the final W=7 |
| `A_historical_direct_interaction/window_selection_W30/` | — | Setting A re-run with history window W=30, used to select the final W=7 |
| `B_either_direction_sameday/` | **B** | Interaction in either direction, same-day negatives, ungrouped 1:10 |
| `B_either_direction_sameday/window_selection_W1/` | — | Setting B re-run with history window W=1; W=7 was retained for greater pair coverage |
| `C_either_direction_observedfuture/` | **C** | Interaction in either direction, observed-future negatives, ungrouped 1:10 |
| `D_samesource_observedfuture/` | **D** | Same universe as C, observed-future negatives, same-source/day grouping, K=5 |
| `E_samesource_sameday/` | **E** | Same universe as D, same-day negatives, same-source/day grouping, K=5 |
| `F_matched_samesource/` | **F** | Same universe as D, observed-future negatives, matched same-source grouping, K=5 |
| `G_direct_or_common_neighbor/` | **G** | Direct-or-common-neighbor candidate universe, same-day negatives, same-source/day grouping, K=5 |

For all settings, **W=7** is the history window used for the results reported
in the paper. The window-selection subfolders under A and B contain the
exploratory runs (W=14, W=30 for A; W=1 for B) that motivated this choice; they
are not separate paper Settings.

### `cross_setting_analysis/`

Notebooks that are not specific to a single Setting A–G, but instead produce
platform-wide or cross-setting results reported in the paper:

- Direct-interaction coverage audit and platform-wide observability audit
  (Figure 2, Table 4 — including the structural coverage estimates for the
  candidate-generation rule underlying Setting G, computed independently of
  Setting G's own model training).
- Cross-setting feature-family ablation (Figure 4).
- Cross-setting result synthesis and plotting (Figure 3 and supplementary numerical results).
- No-future-contamination audit across settings.
- Pairwise descriptive/qualitative comparison and tie-aware ranking
  comparison between Setting D and Setting F.

### `zero_dyadic_distance_audit/`

Notebooks computing the structural-distance distribution between zero-dyadic
block pairs and matched non-block pairs (Table 3: `B1`, `B2`, `B3` in the
filenames). **These are not related to paper Setting B** — the "B1/B2/B3"
naming is a leftover from internal notebook labeling and refers to three
different negative-sampling comparisons (random active pairs, same-source
random active pairs, same-source degree-matched pairs), not to a Setting.

### `preprocessing/`

Notebooks that build the shared raw-data pipeline (actions/events temp
tables, dataset concatenation, URL/language extraction) used as input to all
Settings, prior to any setting-specific candidate generation.

### `figures/`

PDF/PNG versions of the figures included in the paper.

## File naming

Notebook filenames have been standardized for clarity (the original,
messier working filenames are not part of this repository). Within most
setting folders, the pipeline stage is numbered consistently:

`01_dataset_builder` → `02_fingerprint_pair` / `03_fingerprint_user` →
`04_dataset_join` → `05_modeling`

Auxiliary notebooks (feature-coverage checks, ablations, templates) are
named descriptively without a numeric prefix.

## Reproducing results

Each setting folder is generally organized as: dataset builder → feature
fingerprinting (pair-level and/or user-level) → dataset join → modeling,
following the numbering above.

## Randomness and repeated runs

Unless otherwise noted in a notebook, stochastic sampling and model fitting use a
fixed random seed of **42**. The exact seed is set explicitly in the corresponding
notebook (typically through `RANDOM_STATE = 42` or an equivalent variable). Selected
robustness checks additionally rerun lightweight LightGBM models with seeds
**42, 43, 44, 45, and 46**; these checks are separate from the main reported model fit.

Each final model reported in the paper is fitted once using the fixed seed specified
in its notebook. The uncertainty estimates reported in the paper are based on
**1,000 cluster-bootstrap resamples of fixed test-set predictions** and therefore do
not refit the model on each bootstrap sample.

## Model selection and hyperparameters

The main history window is **W=7 days**. Development runs considered **W=1, 7, 14,
and 30 days**: the W=14 and W=30 alternatives are retained under Setting A, while the
W=1 alternative is retained under Setting B. W=7 was used for the paper because it
provided the intended balance between recent behavioral history and candidate-pair
coverage.

Model-family screening is performed on Setting A. The targeted LightGBM tuning cell in
`settings/A_historical_direct_interaction/model_screening/modeling_supervised_strong_baselines.ipynb`
uses **8 configurations** sampled with a fixed seed from the following search space:

- `n_estimators`: {200, 300, 500, 700}
- `learning_rate`: {0.03, 0.05, 0.07}
- `num_leaves`: {31, 63, 127}
- `min_child_samples`: {20, 50, 100}
- `subsample`: {0.8, 0.9, 1.0}
- `colsample_bytree`: {0.8, 0.9, 1.0}
- `reg_alpha`: {0.0, 0.1, 0.5, 1.0}
- `reg_lambda`: {0.0, 0.5, 1.0, 2.0}
- `max_depth`: {-1, 8, 12}

Configurations are selected primarily by **validation average precision**, with
validation ROC-AUC and F1 used as secondary tie-breaking criteria. Classification
thresholds for threshold-dependent metrics are selected on the validation split by
maximizing F1. Final model parameters used in each setting are specified directly in
the corresponding modeling notebook.

For the main LightGBM fits in Settings B--E, the notebooks use 120 trees, learning
rate 0.05, 15 leaves, maximum depth 6, minimum child samples 200, row subsampling
0.8, feature subsampling 0.7, L1 regularization 0.2, L2 regularization 2.0, and
`max_bin=31`; Setting F uses the same configuration with 160 trees. Class weighting
is computed from the training data in each setting. Setting-specific details and any
additional analysis parameters remain explicit in the notebooks.

## Computing environment

The analyses were run in **Google Colab** environments. The recovered package versions
needed to rerun the notebooks are listed in `requirements.txt`. They include, among
others, LightGBM 4.6.0, scikit-learn 1.6.1, pandas 2.2.2, NumPy 2.0.2, SHAP 0.52.0,
and PyTorch 2.11.0. PyTorch was installed as a **CPU-only** build for the original
model-screening environment.

The exact CPU model, RAM allocation, operating-system image, and Python patch version
of the historical Colab sessions were not preserved. Consequently, wall-clock fitting
times should be interpreted as implementation-specific measurements from those runs,
not as hardware-normalized benchmarks.

## Code availability and license

The repository contains the preprocessing, candidate-generation, feature-construction, modeling, evaluation, bootstrap, ablation, structural-audit, and figure-generation code used for the AAAI 2027 paper. The code is publicly available and distributed under the **MIT License** (see `LICENSE`).

