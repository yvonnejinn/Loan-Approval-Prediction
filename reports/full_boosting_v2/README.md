# Full boosting experiment v2

- Run date: 2026-09-06
- Data: Kaggle Playground S4E10 `train.csv`
- Dataset SHA-256: `c72f7a150c1a0fabc779b041bcd19e80d918f32bcbaafbba76e0775f25b76d2a`
- Protocol: 5-fold stratified OOF, seed 42; 3-fold inner sigmoid calibration
- Trees: 400
- Models: Logistic Regression, Random Forest, XGBoost, LightGBM
- Selection metric: OOF Average Precision (PR-AUC)
- Selected model: LightGBM

Calibrated LightGBM results: ROC-AUC 0.956774, PR-AUC 0.875641, Recall 0.729341, F1 0.813301, KS 0.781763, Brier 0.039260.

Files:

- `metrics.json`: complete protocol, model comparison, threshold curve, versions and confusion matrices;
- `leakage_report.json`: pre-training data audit;
- `shap_summary.png`: permutation SHAP on the first 30 test rows.

The SHAP sample is intentionally small because permutation explanation over a calibrated preprocessing/model pipeline is expensive. Treat its ranking as exploratory, not causal or population-stable.

