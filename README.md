# Loan Approval Prediction & Decision Analysis

A runnable Python portfolio project for predicting historical loan approval labels, with fold-local preprocessing, stratified out-of-fold (OOF) validation, probability calibration, threshold analysis, and strict submission checks.

**Target boundary:** `loan_status` represents an approval label. It is not a repayment/default outcome. This project does not estimate probability of default or define a real lending policy.

## Current evidence

The original repository contained only a short README. This version reconstructs the implementation from the supplied project specification.

- Core tests and a small fictional end-to-end experiment are recorded in `reports/verification.json`.
- Full Kaggle training, boosting comparisons, SHAP execution, and MLflow execution have **not** been run in this reconstruction.
- The supplied document reports RF ROC-AUC **0.9348**, PR-AUC **0.8398**, and calibrated Brier **0.0441**. These are **historical owner-supplied claims, not newly verified results**. See `reports/historical_claims.json`.
- There is no verified Kaggle leaderboard score. Do not claim 0.9582.

## Repository layout

```text
src/loan_risk/
  features.py              Stateless application-time features
  leakage.py               Data audit and training guardrails
  modeling.py              Fold-local pipelines and nested calibration
  evaluation.py            Metrics and exploratory threshold costs
  submission.py            Schema, probability and ID checks
scripts/
  run_experiment.py        Audit, OOF comparison, calibration and model persistence
  predict_submission.py    Validated test inference
  explain.py               Optional permutation SHAP for the full pipeline
data/sample/               Fictional offline fixtures, not competition data
tests/test_core.py          Offline unit/integration tests
reports/                   Verification and historical evidence status
docs/                      Original specification, interview guide and setup notes
```

## Install and test

Python 3.10+; Python 3.11 is a suggested local environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Tests also run with `PYTHONPATH=src python -m unittest discover -s tests -v` when core dependencies are already installed.

## Offline smoke test

```bash
python scripts/run_experiment.py \
  --data data/sample/train.csv \
  --output artifacts/smoke \
  --folds 3 --inner-folds 2 --trees 20

python scripts/predict_submission.py \
  --test data/sample/test.csv \
  --sample-submission data/sample/sample_submission.csv \
  --model artifacts/smoke/model.joblib \
  --output artifacts/smoke/submission.csv
```

The sample contains **120 fictional training rows and 30 test rows**. Its scores are only pipeline checks; they cannot support resume performance claims. Use an empty output directory for every experiment.

## Competition data

Download the data from [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10/data), subject to its access and license terms:

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

The supplied specification describes 58,645 training rows, 39,098 test rows and a 14.24% positive rate. Verify these against your downloaded files. Raw data, model binaries, OOF predictions, and submissions are ignored by Git.

## Full experiment

```bash
python scripts/run_experiment.py \
  --data data/raw/train.csv \
  --target loan_status \
  --output artifacts/baseline_v1 \
  --folds 3 --inner-folds 3 --trees 200 \
  --models logistic random_forest
```

Models are selected explicitly so installing an optional package cannot silently change the experiment. The defaults compare balanced Logistic Regression and balanced Random Forest. To include boosting:

```bash
python -m pip install -e ".[boosting]"
python scripts/run_experiment.py \
  --data data/raw/train.csv --output artifacts/boosting_v1 \
  --models logistic random_forest xgboost lightgbm
```

Output files include `leakage_report.json`, `metrics.json`, `oof_predictions.csv`, and `model.joblib`. Metrics record a dataset SHA-256 hash, package versions, fold settings, costs, and model selection. Rebuilt hyperparameters may differ from the historical experiment; exact reproduction is not claimed.

## Validation and leakage controls

1. Audit target values, missing values, duplicates, identical features with conflicting labels, exact target copies, and suspicious post-outcome names.
2. Remove named ID columns. Flag unique remaining columns for manual review; uniqueness alone does not make a continuous measurement an ID.
3. Stop training on duplicate feature rows, conflicts, target copies, or flagged outcome names. Resolve these upstream or implement appropriate grouped validation.
4. Construct stateless loan/income ratio, age/interest interaction, and annual-interest proxy features. Nonpositive income produces a missing ratio rather than infinity.
5. Fit imputation, one-hot encoding, scaling and the model **inside each outer training fold**.
6. Compare models by OOF average precision. For the selected model, run sigmoid calibration **inside each outer fold**, using inner stratified folds. Refit a calibrated model on all training data for inference.

Names are heuristics, not proof of time availability. `cb_person_default_on_file` is intended as historical input; verify source definitions before use. The source `loan_percent_income` and engineered ratio can be redundant; an ablation remains future work.

**Selection limitation:** choosing a model using OOF scores and optimizing a threshold using the same OOF labels introduces selection optimism. These are development estimates. An untouched test set or a full outer model-selection loop is needed for a final generalization claim. Random folds do not measure future drift.

## Metrics and threshold interpretation

| Output | Definition |
|---|---|
| ROC-AUC | Ranking quality across thresholds |
| PR-AUC | Implemented as average precision; not trapezoidal PR integration |
| Recall / F1 | Historical approved-class recognition, reported at 0.5 |
| KS | Maximum TPR minus FPR |
| Brier | Mean squared probability error |
| Threshold curve | FP/FN cost over a 0.01 grid; exploratory only |

`--fp-cost` and `--fn-cost` default to 1. The smallest threshold wins ties. Metrics at the optimized threshold are stored separately from fixed-0.5 metrics. No 0.59 threshold is hard-coded.

## Generate a real submission

```bash
python scripts/predict_submission.py \
  --test data/raw/test.csv \
  --sample-submission data/raw/sample_submission.csv \
  --model artifacts/baseline_v1/model.joblib \
  --output artifacts/baseline_v1/submission.csv
```

The script refuses mismatched schemas, missing/duplicate IDs, reordered sample IDs, unequal row counts, and invalid probabilities. Load only trusted model bundles: joblib/pickle deserialization can execute code.

## Optional explanation and tracking

```bash
python -m pip install -e ".[explain,tracking]"
python scripts/explain.py \
  --data data/raw/test.csv --model artifacts/baseline_v1/model.joblib \
  --output artifacts/baseline_v1/shap_summary.png --rows 30
```

The explanation entry point uses permutation SHAP around the calibrated pipeline. It is limited to a small sample and nonmissing numeric inputs, and categorical values are encoded only for masking and decoded before prediction. Run `run_experiment.py` with `--mlflow` to log parameters, numeric calibrated metrics and local artifacts to the configured MLflow store. Both integrations are implemented but unexecuted here.

## Next work and resume boundary

Run real data first, retain exact experiment artifacts, and then update performance claims. Optuna, SMOTE comparisons, fairness evaluation, and FastAPI serving are not implemented in this version. This synthetic approval-label task must not be presented as a deployed credit-risk or default-prediction system.

See [the evidence-qualified interview guide](docs/PROJECT_PORTFOLIO_GUIDE.md) and [deployment notes](docs/DEPLOYMENT.md).
