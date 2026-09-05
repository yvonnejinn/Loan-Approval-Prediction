"""Stateless features computed from application-time inputs."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ApplicationFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.copy()
        if {"loan_amnt", "person_income"}.issubset(out.columns):
            income = out["person_income"].where(out["person_income"] > 0)
            out["loan_income_ratio"] = out["loan_amnt"] / income
        if {"person_age", "loan_int_rate"}.issubset(out.columns):
            out["age_interest_interaction"] = out["person_age"] * out["loan_int_rate"]
        if {"loan_amnt", "loan_int_rate"}.issubset(out.columns):
            out["annual_interest_proxy"] = out["loan_amnt"] * out["loan_int_rate"] / 100
        return out.replace([np.inf, -np.inf], np.nan)
