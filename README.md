# CARE-Diabetes

Code for the study **"Calibration, uncertainty and transportability of machine-learning models for detecting diabetes in Bangladeshi adults: development and external validation in Bangladesh and the United States"** (manuscript under review).

The pipeline develops eight machine-learning models (logistic regression, random forest, AdaBoost, XGBoost, CatBoost, LightGBM, LSTM and BiLSTM) on the DiaBD community dataset from Bangladesh and evaluates them with a leakage-controlled design. It covers discrimination, calibration and recalibration, clinical baselines, decision curves, Mondrian conformal prediction, a two-stage screening strategy, explainability, robustness analyses and external validation in NHANES 2021-2023 and in the Bangladesh Demographic and Health Surveys (BDHS) 2017-18 and 2022.

> **No data are included in this repository.** See [Data](#data) for how to obtain each dataset.

## Repository structure

```
CARE-Diabetes/
|-- notebooks/
|   `-- CARE_Diabetes_pipeline.ipynb   # original pipeline (steps B1-B17) as run on Kaggle, outputs of the BDHS cells removed
|-- src/                               # one file per notebook cell
|   |-- 00_b00_quick_start.py          # re-creates the session state of B1-B4 (no training)
|   |-- 01_b01_setup.py ... 24_b17_bdhs_validation.py      # original pipeline
|   |-- 25_b18_label_audit.py ... 37_b29_external_tables.py # analyses added in revision
|   `-- utils/                         # small helpers (figure export, table printing)
|-- requirements.txt                   # full analysis environment (pip freeze, Kaggle)
|-- requirements-core.txt              # the core packages and versions only
|-- LICENSE
`-- README.md
```

The files in `src/` are notebook cells. They are **not independent scripts**: they are run in one Python session, top to bottom, because later steps use objects and files created by earlier steps. Every step uses the same locked split (`train_test_split(test_size=0.20, random_state=42, stratify=y)`, then 85/15 into training and validation subsets).

To run a revision step (B18-B29) in a new session, run `00_b00_quick_start.py` first. It repeats steps B1-B3 and defines the B4 functions without training, then checks the split sizes and the LR test ROC-AUC (0.826).

## Steps

Table, figure and section numbers refer to the revised manuscript and its supplement.

### Original pipeline (B1-B17)

| File | Step | Content | Manuscript |
|---|---|---|---|
| 01 | B1 | Setup, locked protocol, package versions, dataset discovery | Section 2.11 |
| 02 | B2 | DiaBD data-quality audit | Section 2.4 |
| 03 | B3 | Plausibility cleaning, baseline table, locked split, training-only preprocessing | Table 2, Tables S2-S3 |
| 04 | B4 | Experiment 1: eight models, 14 predictors | Section 2.5, Table S4 |
| 05 | B5 | Locked test-set evaluation and bootstrap CIs | Table 3, Figure S2, Figure S10, Table S35 |
| 06 | B6a | Calibration, Platt recalibration, Fisher scores | Table S38 |
| 07 | B6b | Predictor ablation | Figure 1, Tables S19 and S37 |
| 08 | B6c-1 | Class-imbalance strategies (none, weighting, SMOTE-NC) | Table S5 |
| 09 | B6c-2 | 5-fold cross-validation and seed robustness | Tables S21-S22 |
| 10 | B7a | SHAP, LIME, permutation importance | Figures S4-S5, Table S40 |
| 11 | B7b | HyperSHAP | Supplementary Note S2, Table S41 |
| 12 | B8 | NHANES 2021-2023 cohort and outcome | Table S1 |
| 13 | B9 | NHANES external validation (Experiment 2) | Table 6, Figure S7, Table S36 |
| 14-15 | B10 | Tables and packaging of outputs | - |
| 16 | B11 | Additional analyses, model updating in NHANES | Table S34 |
| 17 | B12 | Clinical baselines | Tables S12-S13 |
| 18-19 | B13 | Two-stage screening and its figure | Table 5, Figure S6 |
| 20 | B14 | NHANES extended validation (Experiment 3) | Table 6, Figure S8 |
| 21 | B15 | Cross-fitting of the post-processing | Table S25 |
| 22 | B16 | NPV, calibration and subgroup analyses | Tables S23-S24 |
| 23-24 | B17 | BDHS variable scan and validation (Experiments 2 and 4) | Table 7 |

### Analyses added during revision (B18-B29)

| File | Step | Content | Manuscript |
|---|---|---|---|
| 25 | B18 | Outcome-label audit and alternative outcomes | Section 3.3, Table S15 |
| 26 | B19 | Undiagnosed-only external validation, BDHS outcome sensitivity | Table S32 |
| 27 | B20 | Out-of-fold Platt recalibration and conformal calibration | Supplementary Note S3, Tables S24-S25 |
| 28 | B21 | Out-of-fold primary results (calibration, two-stage screening) | Tables 4-5, Table S17, Figure S3 |
| 29 | B22 | Bootstrap optimism correction (200 replicates) | Table S10 |
| 30 | B23 | Paired external differences in ROC-AUC, BDHS rule-out check | Figure 2, Tables S26 and S33 |
| 31 | B24 | Adapted ADA-type risk score | Table S14 |
| 32 | B25 | Concept-shift (interaction) test, membership model | Table S27 |
| 33 | B26 | Design-based CIs for weighted ROC-AUC (Rao-Wu bootstrap) | Tables 6-7 |
| 34 | B27 | Predictor definitions, collinearity, full LR specification | Table 2, Tables S6 and S20 |
| 35-36 | B28 | Pairwise comparisons, subgroups, decision curves | Tables S9, S11, S18, S23 |
| 37 | B29 | External participant flow, cohort comparison, external calibration | Figures S1 and S9, Tables S7, S8, S30, S31 |

## Data

No dataset is redistributed here.

- **DiaBD** (development): Mendeley Data, version 3, doi:[10.17632/m8cgwxs9s6.3](https://doi.org/10.17632/m8cgwxs9s6.3), CC BY 4.0. Described in Prama et al., *Data in Brief* 2025, doi:10.1016/j.dib.2025.111746.
- **NHANES August 2021-August 2023** (external): public-use files from the US National Center for Health Statistics (DEMO_L, BMX_L, GHB_L, GLU_L, DIQ_L, BPXO_L, BPQ_L, MCQ_L).
- **BDHS 2017-18 and 2022** (external): available from [The DHS Program](https://dhsprogram.com) after registration and approval of a research project. Under the DHS terms of use, these data must not be shared or redistributed, so no BDHS file, extract or row-level output is stored in this repository.

Place the downloaded files in the input folder used by `01_b01_setup.py` (on Kaggle, as private datasets).

## Environment

The analyses were run on Kaggle with Python 3.13.15. `requirements.txt` is the complete `pip freeze` of that environment. `requirements-core.txt` lists only the packages used directly:

```
pip install -r requirements-core.txt
```

All random seeds are fixed (42 unless stated otherwise).

## Licence

Code: see `LICENSE`. The datasets keep their own licences and terms of use.
