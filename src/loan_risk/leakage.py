"""Heuristic audit; column names alone cannot establish time availability."""
import re
import pandas as pd


def audit_data(frame, target="loan_status"):
    if target not in frame or frame.empty:
        raise ValueError("A nonempty training table with the target is required")
    y = frame[target]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both classes, encoded as 0 and 1")
    features = frame.drop(columns=target)
    ids = [c for c in features if c.lower() in {"id", "application_id", "customer_id", "userid"}
           or c.lower().endswith("_id")]
    core = features.drop(columns=ids)
    if core.shape[1] == 0:
        raise ValueError("No non-ID features remain")
    copies = [c for c in core if core[c].notna().all() and core[c].eq(y).all()]
    suspicious = [c for c in core if re.search(
        r"approved_date|approval_date|decision_date|repaid|repayment|recovery|outcome|disbursed", c, re.I)]
    hashed = pd.util.hash_pandas_object(core, index=False)
    conflicts = pd.DataFrame({"key": hashed, "y": y}).groupby("key")["y"].nunique()
    return {
        "rows": len(frame), "columns": len(frame.columns),
        "positive_rate": float(y.mean()), "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_feature_rows": int(core.duplicated().sum()),
        "conflicting_feature_groups": int((conflicts > 1).sum()),
        "target_copy_columns": copies, "suspicious_post_outcome_columns": suspicious,
        "removed_id_columns": ids,
        "unique_columns_for_manual_review": [c for c in core if core[c].nunique() == len(core)],
        "limitation": "Heuristics do not prove causal or temporal availability. Review data provenance.",
    }


def validate_audit(report):
    if (report["duplicate_feature_rows"] or report["conflicting_feature_groups"]
            or report["target_copy_columns"] or report["suspicious_post_outcome_columns"]):
        raise ValueError("Leakage audit requires review: inspect leakage_report.json. "
                         "Resolve duplicates or use grouped validation before training.")
