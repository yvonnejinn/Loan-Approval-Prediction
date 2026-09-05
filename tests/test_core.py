import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from loan_risk.features import ApplicationFeatures
from loan_risk.leakage import audit_data, validate_audit
from loan_risk.evaluation import metrics, select_threshold
from loan_risk.modeling import make_pipeline, oof_predict, fit_calibrated
from loan_risk.submission import make_submission


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.read_csv(Path(__file__).parents[1] / "data/sample/train.csv")

    def test_features_do_not_mutate_or_divide_by_zero(self):
        frame = pd.DataFrame({"loan_amnt": [100.0], "person_income": [0.0]})
        original = frame.copy(deep=True)
        result = ApplicationFeatures().fit_transform(frame)
        self.assertTrue(pd.isna(result.loan_income_ratio.iloc[0]))
        pd.testing.assert_frame_equal(frame, original)

    def test_audit_removes_id_but_keeps_unique_numeric(self):
        report = audit_data(self.frame)
        self.assertEqual(report["removed_id_columns"], ["id"])
        validate_audit(report)

    def test_target_copy_is_blocked(self):
        frame = self.frame.assign(leaky=self.frame.loan_status)
        with self.assertRaises(ValueError):
            validate_audit(audit_data(frame))

    def test_conflicting_duplicates_are_blocked(self):
        row = self.frame.iloc[[0]].copy()
        row["id"] = 99999
        row["loan_status"] = 1 - row["loan_status"]
        report = audit_data(pd.concat([self.frame, row], ignore_index=True))
        self.assertEqual(report["conflicting_feature_groups"], 1)
        with self.assertRaises(ValueError):
            validate_audit(report)

    def test_known_metrics(self):
        result = metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertEqual(result["ks"], 1.0)
        self.assertAlmostEqual(result["brier"], 0.025)

    def test_invalid_probabilities_and_costs(self):
        with self.assertRaises(ValueError):
            metrics([0, 1], [0.2, np.nan])
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.2, 0.8], -1, 1)

    def test_threshold_cost(self):
        best = select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(best["mean_cost"], 0)

    def test_nested_oof_and_unseen_categories(self):
        X = self.frame.drop(columns=["id", "loan_status"])
        y = self.frame.loan_status
        estimator = make_pipeline(LogisticRegression(max_iter=1000))
        p, folds = oof_predict(estimator, X, y, folds=3, calibrated=True, inner_folds=2)
        self.assertEqual(len(p), len(X))
        self.assertEqual(set(folds), {0, 1, 2})
        self.assertTrue(np.isfinite(p).all())
        fitted = fit_calibrated(estimator, X, y, inner_folds=2)
        new = X.iloc[:2].copy()
        new["person_home_ownership"] = "UNSEEN_CATEGORY"
        self.assertEqual(fitted.predict_proba(new).shape, (2, 2))

    def test_submission_refuses_reordered_ids(self):
        class Model:
            def predict_proba(self, X):
                return np.tile([0.7, 0.3], (len(X), 1))
        bundle = {"target": "loan_status", "feature_columns": ["amount"],
                  "removed_id_columns": ["id"], "model": Model()}
        test = pd.DataFrame({"id": [10, 11], "amount": [5, 6]})
        sample = pd.DataFrame({"id": [10, 11], "loan_status": [0, 0]})
        self.assertEqual(len(make_submission(test, sample, bundle)), 2)
        with self.assertRaises(ValueError):
            make_submission(test.iloc[::-1], sample, bundle)


if __name__ == "__main__":
    unittest.main()
