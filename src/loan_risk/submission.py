"""Strict schema and ID checks before writing predictions."""
import numpy as np
import pandas as pd


def make_submission(test, sample, bundle, id_column="id"):
    target = bundle["target"]
    if list(sample.columns) != [id_column, target]:
        raise ValueError("Sample columns must be exactly ID then target")
    if id_column not in test or target in test or len(test) != len(sample) or not len(test):
        raise ValueError("Invalid test schema or row count")
    for frame in (test, sample):
        if frame[id_column].isna().any() or not frame[id_column].is_unique:
            raise ValueError("IDs must be present and unique")
    if not np.array_equal(test[id_column].to_numpy(), sample[id_column].to_numpy()):
        raise ValueError("Test IDs must exactly match sample IDs in the same order")
    expected = bundle["feature_columns"]
    allowed = set(expected) | set(bundle["removed_id_columns"])
    if set(test.columns) != allowed:
        raise ValueError(f"Test schema mismatch; expected columns: {sorted(allowed)}")
    p = bundle["model"].predict_proba(test[expected])[:, 1]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid model probabilities")
    return pd.DataFrame({id_column: sample[id_column].to_numpy(), target: p})
