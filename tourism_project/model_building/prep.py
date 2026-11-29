"""Data preparation: clean the raw dataset and create the train/test splits."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"
OUTPUT_DIR = Path.cwd()  # the workflow uploads these files from the repository root as an artifact

TARGET = "ProdTaken"
TEST_SIZE = 0.2
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)
print(f"Loaded {DATA_PATH} -> {df.shape}")

# 1. Remove unnecessary columns: the exported index column and the unique customer identifier
drop_cols = [c for c in df.columns if c.startswith("Unnamed")] + ["CustomerID"]
df = df.drop(columns=drop_cols)
print(f"Dropped columns: {drop_cols}")

# 2. Standardise inconsistent categorical labels
for col in df.select_dtypes(exclude="number").columns:
    df[col] = df[col].str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# 3. Remove duplicate records
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# 4. Report remaining missing values (imputed inside the model pipeline to avoid leakage)
missing = df.isna().sum()
print("Missing values:", missing[missing > 0].to_dict() or "none")

# 5. Stratified train/test split so both sets keep the same purchase rate
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

Xtrain.to_csv(OUTPUT_DIR / "Xtrain.csv", index=False)
Xtest.to_csv(OUTPUT_DIR / "Xtest.csv", index=False)
ytrain.to_csv(OUTPUT_DIR / "ytrain.csv", index=False)
ytest.to_csv(OUTPUT_DIR / "ytest.csv", index=False)

print(f"Train: {Xtrain.shape}, Test: {Xtest.shape}")
print(f"Purchase rate -> train: {ytrain.mean():.3f}, test: {ytest.mean():.3f}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
