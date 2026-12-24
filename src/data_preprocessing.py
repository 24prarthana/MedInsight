
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    """Load the original Kaggle dataset."""

    df = pd.read_csv(RAW_DATA_PATH)

    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    return df


def clean_dataset(df):
    """Clean and prepare the dataset."""

    print("\n--- DATA CLEANING ---")

    print("Original shape:", df.shape)

    # Remove unnecessary ID column
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

    # Remove duplicate records
    duplicates = df.duplicated().sum()
    print("Duplicate records:", duplicates)

    df.drop_duplicates(inplace=True)

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Convert diagnosis into numerical values
    df["diagnosis"] = df["diagnosis"].map({
        "M": 1,
        "B": 0
    })

    # Remove rows with missing target
    df.dropna(subset=["diagnosis"], inplace=True)

    # Handle missing numerical features
    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.drop("diagnosis")

    df[numerical_columns] = df[numerical_columns].fillna(
        df[numerical_columns].median()
    )

    print("\nCleaned shape:", df.shape)

    print("\nDiagnosis distribution:")
    print(df["diagnosis"].value_counts())

    return df


def split_dataset(df):
    """Separate features and target, then split the data."""

    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\n--- DATA SPLITTING ---")

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("Number of features:", X_train.shape[1])

    return X_train, X_test, y_train, y_test


def save_processed_data(df, X_train, X_test, y_train, y_test):

    df.to_csv(
        PROCESSED_DIR / "cleaned_data.csv",
        index=False
    )

    X_train.to_csv(
        PROCESSED_DIR / "X_train.csv",
        index=False
    )

    X_test.to_csv(
        PROCESSED_DIR / "X_test.csv",
        index=False
    )

    y_train.to_csv(
        PROCESSED_DIR / "y_train.csv",
        index=False
    )

    y_test.to_csv(
        PROCESSED_DIR / "y_test.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully!")


def main():

    print("=" * 55)
    print("       HEALTHPREDICT AI - PREPROCESSING")
    print("=" * 55)

    df = load_dataset()

    df = clean_dataset(df)

    X_train, X_test, y_train, y_test = split_dataset(df)

    save_processed_data(
        df,
        X_train,
        X_test,
        y_train,
        y_test
    )



if __name__ == "__main__":
    main()
