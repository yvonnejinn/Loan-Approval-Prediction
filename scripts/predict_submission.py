import argparse
from pathlib import Path
import joblib
import pandas as pd
from loan_risk.submission import make_submission


def main():
    p = argparse.ArgumentParser(description="Load only trusted joblib files; pickle can execute code.")
    p.add_argument("--test", required=True)
    p.add_argument("--sample-submission", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = make_submission(pd.read_csv(args.test), pd.read_csv(args.sample_submission), joblib.load(args.model))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    print(f"Validated and wrote {len(output)} rows to {path}")


if __name__ == "__main__":
    main()
