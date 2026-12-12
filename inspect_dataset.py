"""Summarise the Telco Customer Churn CSV before training any models."""

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_CSV = Path("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_dataset(csv_path):
    """Load the CSV and check that it contains the expected Telco fields."""
    data = pd.read_csv(csv_path)
    required = {"customerID", "Churn", "Contract", "tenure", "MonthlyCharges", "TotalCharges"}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing_columns))}")
    if set(data["Churn"].dropna()) != {"Yes", "No"} or data["Churn"].isna().any():
        raise ValueError("The Churn column must contain both Yes and No, with no other values.")
    return data


def print_summary(data):
    print(f"Dataset size: {len(data):,} rows, {len(data.columns)} columns")
    print(f"Exact duplicate rows: {data.duplicated().sum():,}")
    print(f"Repeated customer IDs: {data['customerID'].dropna().duplicated().sum():,}")

    # A cell containing only spaces is also missing. This leaves the loaded data untouched.
    missing = data.replace(r"^\s*$", pd.NA, regex=True).isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing values by column (including whitespace-only cells)")
    print(missing.to_string() if not missing.empty else "None")

    counts = data["Churn"].value_counts().reindex(["No", "Yes"])
    print("\nChurn distribution")
    for label, count in counts.items():
        print(f"  {label}: {count:,} ({count / len(data):.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?", default=DEFAULT_CSV)
    args = parser.parse_args()

    try:
        data = load_dataset(args.csv_path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not load {args.csv_path}: {error}\n")
    print_summary(data)


if __name__ == "__main__":
    main()
