# Obesity 7-Class Classification — Provenance, Grouped-Split & Biometric Ablation Audit

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![ML](https://img.shields.io/badge/ML-XGBoost_%2B_scikit--learn-1572B6?logo=scikitlearn&logoColor=white)
![BI](https://img.shields.io/badge/Dashboard-Streamlit_%2B_Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-16%2F16_Passing-2E7D32)
![Scope](https://img.shields.io/badge/Scope-Educational_Benchmark_Only-D97706)

Leakage-controlled machine learning audit of the 7-class `NObeyesdad` obesity classification dataset (`20,758` Kaggle Playground Series S4E2 synthetic rows + `2,111` UCI rows = `22,869` labeled rows). Preserves the historical PyCaret notebook (`obesity_risk.ipynb`, `91.36%` un-grouped 10-fold CV) untouched while introducing a reproducible, exact-feature-grouped evaluation pipeline (`src/obesity_audit/`), conflict quarantine, fold-local preprocessing & nested tuning, biometric feature ablations, a full [Model Card](MODEL_CARD.md), and `16/16` unit tests.

> **Educational Benchmark Notice:** This classifier is an educational ML evaluation benchmark only. It has **no clinical validity, diagnostic utility, or medical deployment readiness**.

---

## Executive Audit Summary (Historical vs. Revised Protocol)

| Evaluation Dimension | Historical Notebook (`65570391`) | Revised Grouped Audit (`570a800`) | Audit Takeaway |
|---|---:|---:|---|
| **Data Accounting** | `22,869` pooled rows (no conflict quarantine) | **`22,865` rows / `22,841` exact feature groups** (`18,291` dev + `4,574` sealed test) | Quarantined `4` contradictory-label rows (`2` groups); unlabeled `test.csv` (`13,840` rows) strictly excluded |
| **Split & Tuning Hygiene** | Un-grouped 10-fold PyCaret CV (`91.36%` acc) | **10-fold `StratifiedGroupKFold` Dev CV (`0.9055` macro-F1)** + **single sealed locked test (`0.9054` macro-F1 / `91.36%` acc)** | Exact feature duplicates cannot span train/validation/test boundaries; 1-SE selection chooses `tuned_xgb_full_raw` |
| **Biometric Ablation (Dev CV)** | Not tested | **`0.9055` (full 16) → `0.7437` (no `Weight`/`Height`)** (`-0.1618` drop) | `Weight` + `Height` alone achieve `0.8635` macro-F1 because `NObeyesdad` labels derive directly from BMI cutoffs |
| **Ordinal Error Analysis** | Aggregate accuracy only | **`332 / 395` (`84.05%`) adjacent-band errors** | Top pair (`Overweight I → II`, `56` errors) clusters at median BMI `27.67` right on the ordinal boundary |
| **Cross-Source Transfer (Dev)** | Not tested | **Kaggle → UCI `0.9517`** vs. **UCI → Kaggle `0.8782`** | High synthetic proximity limits any claim of real-world generalization |

See [MODEL_CARD.md](MODEL_CARD.md) for the complete 7×7 held-out confusion matrix, per-class precision/recall/F1 table, repeated `3×5` CV stability, and unseen-category handling (`CALC = Always`).

---

## Interactive Audit Dashboard (Streamlit + Plotly)

[![Obesity 7-Class ML Audit Streamlit Dashboard](https://raw.githubusercontent.com/yuslama/bi-analytics-dashboards/main/screenshots/obesity-streamlit-audit.png)](https://github.com/yuslama/bi-analytics-dashboards)

*Interactive Streamlit + Plotly ablation and locked-test confusion matrix explorer published in [bi-analytics-dashboards](https://github.com/yuslama/bi-analytics-dashboards).*

---

## Pipeline Architecture

```mermaid
flowchart LR
  RAW["train.csv (20,758) +<br/>obesity.csv (2,111)"] --> PROV["provenance.py<br/>(Schema Check & 4-Row Conflict Quarantine)"]
  PROV --> SPLIT["splitting.py<br/>(Exact-Feature Group Split: 18,291 Dev / 4,574 Sealed Test)"]
  SPLIT --> BASE["baselines.py & challenger.py<br/>(Fold-Local Preprocessing, Ablations & 1-SE XGBoost)"]
  BASE --> CARD["model_card.py<br/>(Single Holdout Scoring → MODEL_CARD.md)"]
  BASE --> TESTS["tests/ (16/16 Pytest + Ruff)"]
```

---

## Repository Structure

```text
obesity-risk-prediction-PyCaret/
├── MODEL_CARD.md                  # Full 11B evaluation report, 7x7 confusion matrix & ablations
├── obesity_risk.ipynb             # Original historical PyCaret notebook (preserved unchanged)
├── obesity.csv                    # Original UCI obesity dataset (2,111 rows, ~77% Weka SMOTE)
├── train.csv                      # Kaggle Playground Series S4E2 training set (20,758 rows)
├── test.csv                       # Unlabeled Kaggle competition test set (13,840 rows; excluded)
├── pyproject.toml                 # Package metadata, pytest & ruff configuration
├── src/obesity_audit/
│   ├── cli.py                     # CLI runner (`run-11b` and `--synthetic-demo` modes)
│   ├── schema.py                  # Strict feature schema & ordinal label mapping
│   ├── provenance.py              # Source tracking, duplicate & conflict-group quarantine
│   ├── splitting.py               # Exact-feature grouped dev/test split & SHA-256 manifests
│   ├── features.py                # Fold-local preprocessing & ablation feature-set builders
│   ├── baselines.py               # Majority & Multinomial Logistic Regression grouped CV
│   ├── challenger.py              # Nested fold-local XGBoost tuning, 1-SE selection & holdout
│   ├── model_card.py              # Automated Markdown Model Card generator
│   └── synthetic.py               # Offline synthetic schema fixture generator
└── tests/
    ├── conftest.py
    ├── test_provenance.py
    ├── test_splitting_and_leakage.py
    ├── test_baselines.py
    └── test_challenger_and_holdout.py
```

---

## Quickstart & Reproducibility

```bash
# 1. Create environment & install dev dependencies
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run lint & all 16 unit/leakage/holdout tests
.venv/bin/ruff check src tests
.venv/bin/pytest

# 3. Reproduce full grouped-split audit on local CSVs
PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b --output-dir outputs/11b

# 4. Run offline smoke benchmark using synthetic schema fixture (no CSVs required)
PYTHONPATH=src .venv/bin/python -m obesity_audit.cli run-11b --synthetic-demo --output-dir outputs/11b_synthetic
```

---

## Scope & Limitations

- **Synthetic data provenance:** `obesity.csv` (~77% published Weka SMOTE) and `train.csv` (deep-learning synthetic clone trained on `obesity.csv`) are heavily synthetic; cross-source proximity (`0.9517` vs. `0.8782`) prevents claiming independent real-world generalization.
- **Label-feature coupling:** Because `NObeyesdad` originates from BMI thresholds (`Weight / Height²`), removing `Weight` and `Height` drops Dev CV macro-F1 by `-0.1618` (`0.9055 → 0.7437`).
- **Historical reproducibility note:** Original Google Colab / PyCaret runtime versions and un-grouped fold assignments from `obesity_risk.ipynb` are unrecoverable; historical `91.36%` CV is documented strictly as a stored notebook reference alongside the revised grouped-split benchmark.
