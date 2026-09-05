> Historical owner-supplied specification. Its performance claims have not been reproduced in this reconstruction.

# Loan Approval Prediction & Decision Analysis

A reproducible binary-classification project for Kaggle Playground Series S4E10. The project emphasizes leakage-safe validation, imbalanced-data metrics, probability calibration, threshold analysis, explainability, and auditable experiment artifacts.

> Important: `loan_status` represents whether an application was approved. It is not a repayment or default outcome. This repository predicts historical approval decisions and does not claim to estimate probability of default.

## 1. Project overview

The objective is to estimate `P(loan_status = 1)` for each application. The Kaggle score uses ROC-AUC, while the local evaluation also includes PR-AUC, Recall, F1, KS, and Brier Score so that ranking, minority-class performance, and probability quality are not reduced to one metric.

The first reproducible baseline compares Logistic Regression and Random Forest under stratified out-of-fold cross-validation. XGBoost and LightGBM are automatically added when their packages are installed. The selected model is calibrated and refitted on the full training set before producing the Kaggle submission.

## 2. Data

- Competition: [Kaggle Playground Series S4E10 — Loan Approval Prediction](https://www.kaggle.com/competitions/playground-series-s4e10)
- License: CC BY 4.0, as listed on the Kaggle data page
- Training shape: 58,645 rows × 13 columns
- Test shape: 39,098 rows × 12 columns
- Target: `loan_status`
- Positive-class rate: 14.24%

Features include applicant age and income, home ownership, employment length, loan intent and grade, loan amount and rate, loan-to-income percentage, historical default indicator, and credit-history length.

Raw competition files and trained model binaries are excluded from Git. Download them from Kaggle and place them under `data/raw/`:

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

## 3. Leakage controls

Before training, the pipeline checks:

- exact duplicate rows;
- identical feature rows with conflicting targets;
- columns that exactly copy the target;
- unique ID-like columns;
- suspicious post-decision field names.

Baseline findings:

| Check | Result |
|---|---:|
| Duplicate rows | 0 |
| Conflicting duplicate feature rows | 0 |
| Exact target-copy columns | 0 |
| Suspicious post-outcome columns | 0 |
| Removed ID-like columns | `id` |

`cb_person_default_on_file` is retained because it describes prior credit history available at application time. It is not the outcome of the current application.

All imputing, scaling, and one-hot encoding are fitted inside each training fold through a scikit-learn `Pipeline`.

## 4. Feature engineering

The current version adds only features available at application time:

- `loan_income_ratio = loan_amnt / person_income`;
- `age_interest_interaction = person_age × loan_int_rate`;
- `annual_interest_proxy = loan_amnt × loan_int_rate / 100`.

The source dataset already contains `loan_percent_income`. Keeping both versions allows the experiment to detect rounding or definition differences, but future ablation tests should determine whether the engineered ratio adds value.

## 5. Modeling and validation

Baseline protocol:

- 3-fold `StratifiedKFold`;
- shuffle enabled, `random_state=42`;
- out-of-fold probabilities for every training row;
- model selection by PR-AUC;
- sigmoid probability calibration using nested cross-validation;
- equal false-positive and false-negative costs for the first threshold baseline.

Why stratification matters: only 14.24% of rows have `loan_status=1`, so each fold must preserve approximately the same class distribution.

## 6. Reproduced results

| Model | ROC-AUC | PR-AUC | Recall | F1 | KS | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9053 | 0.7060 | 0.8230 | 0.6006 | 0.6797 | 0.1155 |
| Random Forest | 0.9348 | 0.8398 | 0.7291 | 0.8003 | 0.7331 | 0.0478 |
| Calibrated Random Forest | 0.9351 | 0.8392 | 0.6978 | 0.7963 | 0.7330 | 0.0441 |

The Random Forest provides the strongest baseline ranking performance. Sigmoid calibration lowers Brier Score from 0.0478 to 0.0441 while preserving ROC-AUC. Under equal error costs, the selected threshold is 0.59.

Machine-readable results:

- `reports/baseline_v1/metrics.json`
- `reports/baseline_v1/leakage_report.json`

The generated 39,098-row submission passed checks for column order, unique IDs, missing values, probability bounds, and exact ID alignment with the sample submission.

No public leaderboard score is claimed yet. The previously drafted 0.9582 figure must not be used unless supported by a Kaggle submission record.

## 7. Repository layout

```text
.
├── data/sample/                    # Small schema example
├── reports/baseline_v1/            # Versioned metrics and leakage evidence
├── scripts/
│   ├── run_experiment.py           # Validation, calibration, selection, persistence
│   ├── predict_submission.py       # Test inference and submission checks
│   └── explain.py                  # SHAP explanation entry point
├── src/loan_risk/
│   ├── features.py                 # Application-time feature engineering
│   ├── leakage.py                  # Leakage audit
│   ├── modeling.py                 # Fold-safe preprocessing and OOF prediction
│   └── evaluation.py               # AUC, PR-AUC, Recall, F1, KS, Brier, threshold
└── tests/test_core.py              # Offline core tests
```

## 8. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

The full dependency set includes scikit-learn, XGBoost, LightGBM, Optuna, SHAP, MLflow, and Matplotlib. The reproduced baseline used the packages available locally: pandas, NumPy, and scikit-learn.

## 9. Reproduce the baseline

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --data data/raw/train.csv \
  --target loan_status \
  --output artifacts/baseline_v1 \
  --folds 3
```

Outputs:

```text
artifacts/baseline_v1/leakage_report.json
artifacts/baseline_v1/metrics.json
artifacts/baseline_v1/model.joblib
```

The model bundle is about 214 MB and is intentionally ignored by Git.

## 10. Generate a Kaggle submission

```bash
PYTHONPATH=src python scripts/predict_submission.py \
  --test data/raw/test.csv \
  --sample-submission data/raw/sample_submission.csv \
  --model artifacts/baseline_v1/model.joblib \
  --output artifacts/baseline_v1/submission.csv
```

The script refuses to write a submission if row counts differ or test IDs do not exactly match the sample submission.

## 11. Explainability and experiment tracking

After installing SHAP:

```bash
PYTHONPATH=src python scripts/explain.py \
  --data data/raw/test.csv \
  --model artifacts/baseline_v1/model.joblib \
  --output artifacts/baseline_v1/shap_summary.png
```

When MLflow is installed, `run_experiment.py` records the validation settings, selected model, threshold costs, calibrated metrics, and generated artifacts. Without MLflow, the same JSON and model artifacts are still written locally.

SHAP and MLflow execution results are not included in the current evidence because those optional packages were unavailable during the baseline run.

## 12. Metric interpretation

- **ROC-AUC:** ranking quality across all classification thresholds; matches the Kaggle metric.
- **PR-AUC:** more informative about the 14.24% positive class.
- **Recall:** proportion of historically approved applications classified as positive at a chosen threshold.
- **F1:** balance of precision and recall at a chosen threshold.
- **KS:** maximum separation between positive and negative score distributions.
- **Brier Score:** mean squared error of predicted probabilities; lower is better.

Threshold optimization here reproduces historical approval labels. It must not be presented as a real lending policy without outcome data, fairness review, regulatory controls, and explicit business costs.

## 13. Limitations

- The Kaggle data are synthetic and model historical approval labels, not repayment behavior.
- Random cross-validation does not test temporal drift because the data have no decision timestamp.
- Sensitive-group fairness cannot be fully evaluated without suitable protected-attribute data and governance.
- An approval model may reproduce historical policy bias even when predictive metrics are strong.
- The current result compares only Logistic Regression and Random Forest in the executed environment.

## 14. Next milestones

1. Run LightGBM and XGBoost under the same folds.
2. Use Optuna only inside cross-validation and preserve a clean outer evaluation layer.
3. Compare class weighting and fold-local SMOTE rather than resampling before the split.
4. Generate SHAP global and local explanation artifacts.
5. Upload the generated submission and record the actual Kaggle public score.
6. Add a FastAPI endpoint only after the model and decision threshold are frozen.

## 15. Resume evidence boundary

Safe to claim now: dataset audit, leakage-safe stratified OOF validation, Logistic Regression/Random Forest comparison, the reproduced metrics above, sigmoid calibration, threshold analysis, model persistence, and validated submission generation.

Do not claim XGBoost/LightGBM/Optuna/SMOTE improvements, SHAP findings, MLflow execution, FastAPI deployment, default-risk prediction, or a Kaggle leaderboard score until corresponding evidence is generated.
