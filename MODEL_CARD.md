# Model Card — Obesity Risk Classification Audit (11B)

## 1. Model Overview & Intended Scope

- **Selected model (1-SE rule on dev CV):** `tuned_xgb_full_raw` (family: `xgboost`, feature set: `full_raw`)
- **Source repository revision:** `6557039164af7147b293259b818b3d95019654ed`
- **Protocol:** `grouped_locked_test_nested_fold_local_tuning_1se_selection` (`random_state=42`)
- **Environment:** Python `3.12.13`, numpy `2.5.5`, pandas `3.1.2`, scikit-learn `1.10.0`, xgboost `3.4.1`
- **Intended use:** Educational ML audit benchmark only.
- **Out of scope:** Not validated for clinical diagnosis, patient risk scoring, medical triage, or deployment. Never fit on or score ground-truth accuracy from unlabeled `test.csv`.

## 2. Data Provenance & Split Accounting

- Combined labeled inputs before exclusions: **20,758** (`competition_s4e2`) + **2,111** (`original_uci`) = **22,869** rows (`0` nulls).
- Quarantined contradictory-label exact feature groups: **2** groups (**4** rows) excluded before splitting.
- Modeling rows: **22,865** (**22,841** exact feature groups).
- Dev partition (10-fold grouped CV): **18,291** rows (SHA-256 `927b474c1a43816e...`).
- Locked test partition (evaluated once after selection): **4,574** rows (SHA-256 `97860c2fe8704f35...`).
- Unlabeled competition `test.csv` (`13,840` rows) was never used for fitting/selection.

## 3. Historical Reference vs Revised Protocol (T4)

- **Historical stored notebook (`65570391`, un-grouped random 10-fold PyCaret CV, no conflict quarantine):** Tuned XGBoost mean accuracy `0.9136` (SD `0.0094`), Logistic Regression `0.8689`, Dummy `0.1911`.
- **Revised 11B protocol (grouped 10-fold dev CV, fold-local preprocessing, nested fold-local XGBoost tuning):**

| Candidate | Complexity | Dev CV Macro-F1 (SE) | Dev CV Balanced Acc | Dev CV Accuracy | Within 1 SE |
|---|---:|---:|---:|---:|---|
| `majority` | 1 | `0.0458` (`0.0000`) | `0.1429` | `0.1911` | No |
| `logistic_full_raw` | 2 | `0.8559` (`0.0021`) | `0.8568` | `0.8692` | No |
| `logistic_full_plus_bmi` | 3 | `0.8602` (`0.0021`) | `0.8611` | `0.8731` | No |
| `tuned_xgb_full_raw` | 4 | `0.9055` (`0.0023`) | `0.9053` | `0.9141` | Yes |
| `tuned_xgb_full_plus_bmi` | 5 | `0.9050` (`0.0024`) | `0.9048` | `0.9135` | Yes |

- **1-SE Selection Decision:** Strongest dev-CV macro-F1 is `tuned_xgb_full_raw` (`0.9055` ± `0.0023` SE, threshold `0.9032`). Selected simplest qualifying model: **`tuned_xgb_full_raw`**.

## 4. Feature Ablation Audit — Weight, Height & Derived BMI (R4, Dev CV Only)

| Feature Set | Model | Dev CV Macro-F1 (SE) | Dev CV Balanced Acc | Dev CV Accuracy | Adjacent Error Share |
|---|---|---:|---:|---:|---:|
| `full_raw` | `multinomial_logistic_regression` | `0.8559` (`0.0021`) | `0.8568` | `0.8692` | `89.13%` |
| `full_raw` | `tuned_xgboost` | `0.9055` (`0.0023`) | `0.9053` | `0.9141` | `86.45%` |
| `full_plus_bmi` | `multinomial_logistic_regression` | `0.8602` (`0.0021`) | `0.8611` | `0.8731` | `89.92%` |
| `full_plus_bmi` | `tuned_xgboost` | `0.9050` (`0.0024`) | `0.9048` | `0.9135` | `86.79%` |
| `without_weight_height` | `multinomial_logistic_regression` | `0.5742` (`0.0041`) | `0.5903` | `0.6253` | `49.99%` |
| `without_weight_height` | `tuned_xgboost` | `0.7437` (`0.0026`) | `0.7438` | `0.7675` | `54.56%` |
| `measurements_only` | `multinomial_logistic_regression` | `0.8071` (`0.0023`) | `0.8083` | `0.8178` | `91.60%` |
| `measurements_only` | `tuned_xgboost` | `0.8635` (`0.0032`) | `0.8631` | `0.8731` | `88.37%` |

## 5. Repeated Grouped CV Stability & Source-Shift Sensitivity (Dev Only)

- Repeated grouped CV (`3x5` = `15` folds):
  - `majority` (`full_raw`): macro-F1 `0.0458` (SD `0.0000`), balanced acc `0.1429`
  - `logistic_full_raw` (`full_raw`): macro-F1 `0.8548` (SD `0.0053`), balanced acc `0.8558`
  - `tuned_xgb_full_raw` (`full_raw`): macro-F1 `0.9074` (SD `0.0027`), balanced acc `0.9072`
- Cross-source transfer on dev:
  - `logistic`: `competition -> original` macro-F1 `0.8947` (acc `0.8983`); `original -> competition` macro-F1 `0.8041` (acc `0.8237`)
  - `tuned_xgb`: `competition -> original` macro-F1 `0.9517` (acc `0.9533`); `original -> competition` macro-F1 `0.8782` (acc `0.8900`)

## 6. Single Held-Out Locked Test Result (Evaluated Once After Selection)

- **Model:** `tuned_xgb_full_raw` (`full_raw`), refitted on all `18,291` dev rows and scored once on `4,574` locked test rows.
- **Locked Test Metrics:** Accuracy **`0.9136`**, Macro-F1 **`0.9054`**, Weighted-F1 **`0.9137`**, Balanced Accuracy **`0.9055`**.
- **Missing Support Labels (T3):** `[]`
- **Unseen Holdout Categories Handled (T2):** `{'CALC': ['Always']}`

### Held-Out Per-Source Breakdown

| Source | Support | Accuracy | Macro-F1 | Balanced Acc |
|---|---:|---:|---:|---:|
| `competition_s4e2` | 4,157 | `0.9083` | `0.8980` | `0.8980` |
| `original_uci` | 417 | `0.9664` | `0.9661` | `0.9664` |

### Held-Out Per-Class Precision, Recall, F1 & Support

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Insufficient_Weight` | `0.9288` | `0.9338` | `0.9313` | 559 |
| `Normal_Weight` | `0.8776` | `0.8828` | `0.8802` | 674 |
| `Overweight_Level_I` | `0.8211` | `0.8029` | `0.8119` | 543 |
| `Overweight_Level_II` | `0.8258` | `0.8434` | `0.8345` | 562 |
| `Obesity_Type_I` | `0.9066` | `0.9066` | `0.9066` | 653 |
| `Obesity_Type_II` | `0.9815` | `0.9746` | `0.9781` | 709 |
| `Obesity_Type_III` | `0.9966` | `0.9943` | `0.9954` | 874 |

### Held-Out 7x7 Confusion Matrix (Total = `4,574`)

| True \ Pred | IW | NW | OW1 | OW2 | OB1 | OB2 | OB3 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Insufficient_Weight` (IW) | 522 | 32 | 3 | 2 | 0 | 0 | 0 | 559 |
| `Normal_Weight` (NW) | 35 | 595 | 36 | 8 | 0 | 0 | 0 | 674 |
| `Overweight_Level_I` (OW1) | 4 | 42 | 436 | 56 | 5 | 0 | 0 | 543 |
| `Overweight_Level_II` (OW2) | 0 | 7 | 36 | 474 | 42 | 3 | 0 | 562 |
| `Obesity_Type_I` (OB1) | 1 | 2 | 17 | 30 | 592 | 9 | 2 | 653 |
| `Obesity_Type_II` (OB2) | 0 | 0 | 1 | 4 | 12 | 691 | 1 | 709 |
| `Obesity_Type_III` (OB3) | 0 | 0 | 2 | 0 | 2 | 1 | 869 | 874 |

### Adjacent-Class Error Breakdown (Held-Out)

- Total errors: **`395`** / `4,574` (error rate `0.0864`).
- Adjacent ordinal errors (`|Δ| = 1`): **`332`** (**`84.05%`** of all errors); non-adjacent (`|Δ| >= 2`): `63`.
- Top confused pairs:
  - `Overweight_Level_I` -> `Overweight_Level_II`: `56` errors (`14.18%`, adjacent)
  - `Overweight_Level_I` -> `Normal_Weight`: `42` errors (`10.63%`, adjacent)
  - `Overweight_Level_II` -> `Obesity_Type_I`: `42` errors (`10.63%`, adjacent)
  - `Normal_Weight` -> `Overweight_Level_I`: `36` errors (`9.11%`, adjacent)
  - `Overweight_Level_II` -> `Overweight_Level_I`: `36` errors (`9.11%`, adjacent)
- **Explained top error (`Overweight_Level_I -> Overweight_Level_II`):** Misclassified rows (`n=56`, by source `{'competition_s4e2': 55, 'original_uci': 1}`) have median BMI `27.67` (p10–p90 `25.74–29.35`), sitting directly in the overlap band between correctly classified `Overweight_Level_I` (median BMI `25.95`) and `Overweight_Level_II` (median BMI `28.02`).

## 7. Limitations & Reproducibility

- Both `original_uci` (~77% published Weka SMOTE) and `competition_s4e2` (synthetic deep-learning table trained on `original_uci`) are heavily synthetic; cross-source proximity prevents claiming independent clinical generalization.
- Body measurements (`Weight`, `Height`, and derived `BMI`) dominate label predictability because `NObeyesdad` was originally derived from BMI thresholds.
- **Reproduce full 11B run (requires local CSVs):**
  ```bash
  PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b --output-dir outputs/11b
  ```
- **Reproduce offline with synthetic schema fixture (no raw CSVs required):**
  ```bash
  PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b --synthetic-demo --output-dir outputs/11b_synthetic
  ```
