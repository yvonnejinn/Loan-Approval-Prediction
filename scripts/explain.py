"""Permutation SHAP over the complete calibrated pipeline, including raw categories."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rows", type=int, default=30)
    args = p.parse_args()
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bundle = joblib.load(args.model)  # Trusted local model bundles only.
    frame = pd.read_csv(args.data)[bundle["feature_columns"]]
    if args.rows < 1 or frame.empty:
        raise ValueError("At least one explanation row is required")
    # SHAP maskers require numeric arrays. Encode categories only for masking,
    # then decode before passing each masked sample to the original pipeline.
    encoded, categories = frame.copy(), {}
    for column in frame.select_dtypes(exclude=np.number):
        cat = pd.Categorical(frame[column])
        categories[column] = list(cat.categories)
        encoded[column] = cat.codes.astype(float)
    numeric_missing = encoded.isna().any()
    for col in encoded:
        if numeric_missing[col]:
            raise ValueError("This explanation entry point requires nonmissing numeric inputs")

    def predict(values):
        decoded = pd.DataFrame(values, columns=frame.columns)
        for col, labels in categories.items():
            decoded[col] = [labels[int(i)] if int(i) >= 0 else np.nan for i in decoded[col]]
        return bundle["model"].predict_proba(decoded)[:, 1]

    background = encoded.sample(min(50, len(encoded)), random_state=42)
    explainer = shap.Explainer(predict, background.to_numpy(), algorithm="permutation",
                               feature_names=list(frame.columns), seed=42)
    values = explainer(encoded.head(args.rows).to_numpy(), max_evals=2 * encoded.shape[1] + 1)
    shap.plots.beeswarm(values, show=False)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight", dpi=160)


if __name__ == "__main__":
    main()
