import pandas as pd
import os

DATA_PATH="data/raw/data.csv"

print("=" * 55)
print("          BREAST DX")
print("       DATASET VERIFICATION")
print("=" * 55)

if not os.path.exists(DATA_PATH):
    print("dataset not found")
    print("place data.csv inside data/raw/.")
    raise FileNotFoundError(DATA_PATH)

df=pd.read_csv(DATA_PATH)

df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

print("\nDATASET LOADED SUCCESSFULLY")

print("\nDataset shape:")
print(df.shape)

print("\nFirst five records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDiagnosis distribution:")
print(df["diagnosis"].value_counts())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nData types:")
print(df.dtypes.value_counts())

print("\nDataset verification completed!")