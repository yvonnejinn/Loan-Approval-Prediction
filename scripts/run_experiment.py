"""Train reproducible OOF baselines; optional MLflow logging is explicit."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import joblib
import pandas as pd
from loan_risk.leakage import audit_data, validate_audit
from loan_risk.modeling import candidates, oof_predict, fit_calibrated
from loan_risk.evaluation import metrics, select_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="loan_status")
    parser.add_argument("--output", required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--models", nargs="+", default=["logistic", "random_forest"])
    parser.add_argument("--fp-cost", type=float, default=1)
    parser.add_argument("--fn-cost", type=float, default=1)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty; use a new run name")
    frame = pd.read_csv(args.data)
    audit = audit_data(frame, args.target)
    (out / "leakage_report.json").write_text(json.dumps(audit, indent=2))
    validate_audit(audit)
    y = frame[args.target].astype(int)
    X = frame.drop(columns=[args.target] + audit["removed_id_columns"])
    models = candidates(args.models, args.seed, args.trees)
    reports, predictions = {}, pd.DataFrame({"row_number": range(len(y)), "target": y})
    for name, estimator in models.items():
        p, fold_ids = oof_predict(estimator, X, y, args.folds, args.seed)
        reports[name] = metrics(y, p)
        predictions[name] = p
        predictions["fold"] = fold_ids
    best = max(reports, key=lambda name: reports[name]["pr_auc_average_precision"])
    p, _ = oof_predict(models[best], X, y, args.folds, args.seed, True, args.inner_folds)
    predictions["calibrated"] = p
    threshold = select_threshold(y, p, args.fp_cost, args.fn_cost)
    version_names = ["numpy", "pandas", "scikit-learn", "joblib"]
    version_names += [name for name in ("xgboost", "lightgbm") if name in args.models]
    report = {"protocol": vars(args), "selection_metric": "average_precision",
              "selected_model": best, "models_at_threshold_0.5": reports,
              "calibrated_at_threshold_0.5": metrics(y, p),
              "exploratory_threshold": threshold,
              "exploratory_metrics_at_selected_threshold": metrics(y, p, threshold["threshold"]),
              "dataset_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
              "versions": {n: importlib.metadata.version(n) for n in version_names},
              "python": platform.python_version(),
              "evidence_scope": "Results describe only the supplied dataset; sample runs are not Kaggle results.",
              "evaluation_caveat": "Preprocessing and calibration are fold-local. Model selection and threshold "
              "search reuse OOF labels; chosen-model metrics are development estimates, not a locked final test."}
    model = fit_calibrated(models[best], X, y, args.inner_folds, args.seed)
    joblib.dump({"model": model, "target": args.target, "feature_columns": list(X.columns),
                 "removed_id_columns": audit["removed_id_columns"],
                 "threshold": threshold["threshold"], "versions": report["versions"]}, out / "model.joblib")
    predictions.to_csv(out / "oof_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.mlflow:
        import mlflow
        with mlflow.start_run():
            mlflow.log_params({k: str(v) for k, v in vars(args).items()})
            mlflow.log_metrics({k: v for k, v in report["calibrated_at_threshold_0.5"].items()
                                if isinstance(v, (int, float))})
            mlflow.log_artifacts(str(out))
    print(json.dumps({"selected_model": best, "output": str(out),
                      "calibrated": report["calibrated_at_threshold_0.5"]}, indent=2))


if __name__ == "__main__":
    main()
