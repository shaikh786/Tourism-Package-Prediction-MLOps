"""Dataset registration: validate the raw tourism dataset kept in the repository."""
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"

TARGET = "ProdTaken"
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome",
]
BINARY_COLUMNS = ["ProdTaken", "Passport", "OwnCar"]
CATEGORICAL_COLUMNS = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation",
]


def validate(df: pd.DataFrame) -> list:
    """Return a list of validation errors (an empty list means the dataset is valid)."""
    errors = []

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing expected columns: {missing}")

    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        # Not fatal: an exported index column (e.g. 'Unnamed: 0') is removed in data preparation.
        print(f"[warn] Extra columns not in the data dictionary (dropped later): {extra}")

    if df.empty:
        errors.append("Dataset is empty")
    if missing:
        return errors

    for col in BINARY_COLUMNS:
        bad = set(df[col].dropna().unique()) - {0, 1}
        if bad:
            errors.append(f"{col} must be 0/1 but contains {sorted(bad)}")

    if df["CustomerID"].duplicated().any():
        errors.append("CustomerID contains duplicates")
    if not df["Age"].between(18, 100).all():
        errors.append("Age outside the expected 18-100 range")
    if not df["CityTier"].isin([1, 2, 3]).all():
        errors.append("CityTier must be 1, 2 or 3")
    return errors


def main() -> int:
    if not DATA_PATH.exists():
        print(f"ERROR: dataset not found at {DATA_PATH}")
        return 1

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset registered from: {DATA_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    errors = validate(df)
    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f" - {e}")
        return 1

    print("Column check passed: all expected columns are present.\n")
    print("Data types:")
    print(df.dtypes.to_string(), "\n")
    print("Missing values per column:")
    nulls = df.isna().sum()
    print(nulls[nulls > 0].to_string() if nulls.any() else "none", "\n")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Target distribution ({TARGET}):")
    print(df[TARGET].value_counts(normalize=True).round(3).to_string(), "\n")
    print("Categorical value counts:")
    for col in CATEGORICAL_COLUMNS:
        print(f"  {col}: {df[col].value_counts().to_dict()}")
    print("\nNumeric summary:")
    print(df.describe().T.round(2).to_string())
    print("\nVALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
