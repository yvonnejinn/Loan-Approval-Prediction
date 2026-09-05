"""Fold-local preprocessing and nested calibration."""
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .features import ApplicationFeatures


def make_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("features", ApplicationFeatures()), ("preprocess", prep), ("model", model)])


def candidates(names=("logistic", "random_forest"), seed=42, trees=200):
    result = {}
    for name in names:
        if name == "logistic":
            estimator = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        elif name == "random_forest":
            estimator = RandomForestClassifier(n_estimators=trees, min_samples_leaf=2,
                         class_weight="balanced", random_state=seed, n_jobs=-1)
        elif name == "xgboost":
            from xgboost import XGBClassifier
            estimator = XGBClassifier(n_estimators=trees, max_depth=4, learning_rate=0.05,
                         eval_metric="logloss", random_state=seed, n_jobs=1)
        elif name == "lightgbm":
            from lightgbm import LGBMClassifier
            estimator = LGBMClassifier(n_estimators=trees, learning_rate=0.05,
                         random_state=seed, n_jobs=1, verbosity=-1)
        else:
            raise ValueError(f"Unknown model: {name}")
        result[name] = make_pipeline(estimator)
    if not result:
        raise ValueError("Select at least one model")
    return result


def oof_predict(estimator, X, y, folds=3, seed=42, calibrated=False, inner_folds=3):
    if folds < 2 or y.value_counts().min() < folds:
        raise ValueError("Each class needs at least one example per outer fold")
    output = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=int)
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, valid) in enumerate(split.split(X, y)):
        model = clone(estimator)
        if calibrated:
            if inner_folds < 2 or y.iloc[train].value_counts().min() < inner_folds:
                raise ValueError("Not enough minority examples for inner calibration folds")
            inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
            model = CalibratedClassifierCV(model, method="sigmoid", cv=inner, ensemble=False)
        model.fit(X.iloc[train], y.iloc[train])
        output[valid] = model.predict_proba(X.iloc[valid])[:, 1]
        fold_ids[valid] = fold
    if not np.isfinite(output).all():
        raise RuntimeError("Incomplete OOF predictions")
    return output, fold_ids


def fit_calibrated(estimator, X, y, inner_folds=3, seed=42):
    if inner_folds < 2 or y.value_counts().min() < inner_folds:
        raise ValueError("Insufficient examples for final calibration")
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    return CalibratedClassifierCV(clone(estimator), method="sigmoid", cv=inner, ensemble=False).fit(X, y)
