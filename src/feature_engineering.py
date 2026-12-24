
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 1. FEATURE ENGINEERING
# --------------------------------------------------

def create_engineered_features(X):

    engineered = X.copy()

    # Shape irregularity indicators
    engineered["radius_texture_ratio"] = (
        engineered["radius_mean"] /
        (engineered["texture_mean"] + 1e-8)
    )

    engineered["area_perimeter_ratio"] = (
        engineered["area_mean"] /
        (engineered["perimeter_mean"] + 1e-8)
    )

    engineered["compactness_to_concavity"] = (
        engineered["compactness_mean"] /
        (engineered["concavity_mean"] + 1e-8)
    )

    engineered["radius_area_relationship"] = (
        engineered["radius_mean"] ** 2 /
        (engineered["area_mean"] + 1e-8)
    )

    return engineered


def save_engineered_features(X_train, X_test):

    X_train_engineered = create_engineered_features(X_train)
    X_test_engineered = create_engineered_features(X_test)

    X_train_engineered.to_csv(
        DATA_DIR / "X_train_engineered.csv",
        index=False
    )

    X_test_engineered.to_csv(
        DATA_DIR / "X_test_engineered.csv",
        index=False
    )

    print("\nEngineered feature count:", X_train_engineered.shape[1])

    return X_train_engineered, X_test_engineered


# --------------------------------------------------
# 2. MULTICOLLINEARITY ANALYSIS (VIF)
# --------------------------------------------------

def calculate_vif(X):

    print("\n--- VIF ANALYSIS ---")

    # VIF is calculated on training data only
    X_numeric = X.select_dtypes(include=np.number).copy()

    # Remove constant columns
    X_numeric = X_numeric.loc[
        :, X_numeric.nunique() > 1
    ]

    # Scale to improve numerical stability
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_numeric),
        columns=X_numeric.columns
    )

    vif_data = []

    for i, column in enumerate(X_scaled.columns):

        try:
            vif = variance_inflation_factor(
                X_scaled.values, i
            )

        except Exception:
            vif = np.inf

        vif_data.append({
            "Feature": column,
            "VIF": vif
        })

    vif_df = pd.DataFrame(vif_data)

    vif_df = vif_df.sort_values(
        by="VIF",
        ascending=False
    )

    vif_df.to_csv(
        REPORT_DIR / "vif_analysis.csv",
        index=False
    )

    print(vif_df.head(15).to_string(index=False))

    plt.figure(figsize=(12, 9))

    plot_df = vif_df.head(15).copy()
    plot_df["VIF"] = plot_df["VIF"].replace(
        [np.inf, -np.inf], np.nan
    )

    sns.barplot(
        data=plot_df,
        x="VIF",
        y="Feature"
    )

    plt.title("Top 15 Features - VIF Analysis")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "vif_analysis.png",
        dpi=300
    )

    plt.close()

    return vif_df


# --------------------------------------------------
# 3. MUTUAL INFORMATION
# --------------------------------------------------

def mutual_information_analysis(X, y):

    print("\n--- MUTUAL INFORMATION ---")

    scores = mutual_info_classif(
        X,
        y,
        random_state=42
    )

    mi_df = pd.DataFrame({
        "Feature": X.columns,
        "Mutual Information": scores
    })

    mi_df = mi_df.sort_values(
        by="Mutual Information",
        ascending=False
    )

    mi_df.to_csv(
        REPORT_DIR / "mutual_information.csv",
        index=False
    )

    print(mi_df.head(15).to_string(index=False))

    plt.figure(figsize=(12, 9))

    sns.barplot(
        data=mi_df.head(15),
        x="Mutual Information",
        y="Feature"
    )

    plt.title("Top 15 Features - Mutual Information")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "mutual_information.png",
        dpi=300
    )

    plt.close()

    return mi_df


# --------------------------------------------------
# 4. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

def random_forest_importance(X, y):

    print("\n--- RANDOM FOREST FEATURE IMPORTANCE ---")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X, y)

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    print(importance_df.head(15).to_string(index=False))

    plt.figure(figsize=(12, 9))

    sns.barplot(
        data=importance_df.head(15),
        x="Importance",
        y="Feature"
    )

    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "random_forest_importance.png",
        dpi=300
    )

    plt.close()

    return importance_df


# --------------------------------------------------
# 5. PRINCIPAL COMPONENT ANALYSIS
# --------------------------------------------------

def perform_pca(X_train, X_test):

    print("\n--- PRINCIPAL COMPONENT ANALYSIS ---")

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)

    # Fit PCA only on training data
    pca = PCA(random_state=42)

    train_pca = pca.fit_transform(train_scaled)
    test_pca = pca.transform(test_scaled)

    cumulative_variance = np.cumsum(
        pca.explained_variance_ratio_
    )

    n_components = np.searchsorted(
        cumulative_variance, 0.95
    ) + 1

    print("Original feature count:", X_train.shape[1])
    print("Components for 95% variance:", n_components)
    print(
        "Variance retained:",
        round(cumulative_variance[n_components - 1] * 100, 2),
        "%"
    )

    # Save PCA results
    pca_train_df = pd.DataFrame(
        train_pca[:, :n_components],
        columns=[
            f"PC{i + 1}" for i in range(n_components)
        ]
    )

    pca_test_df = pd.DataFrame(
        test_pca[:, :n_components],
        columns=[
            f"PC{i + 1}" for i in range(n_components)
        ]
    )

    pca_train_df.to_csv(
        DATA_DIR / "X_train_pca.csv",
        index=False
    )

    pca_test_df.to_csv(
        DATA_DIR / "X_test_pca.csv",
        index=False
    )

    # Explained variance plot
    plt.figure(figsize=(11, 6))

    plt.plot(
        range(1, len(cumulative_variance) + 1),
        cumulative_variance,
        marker="o"
    )

    plt.axhline(
        y=0.95,
        linestyle="--",
        label="95% variance"
    )

    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")

    plt.title("PCA - Cumulative Explained Variance")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "pca_explained_variance.png",
        dpi=300
    )

    plt.close()

    return pca, scaler, n_components


# --------------------------------------------------
# 6. FEATURE SELECTION
# --------------------------------------------------

def select_features(mi_df, importance_df):

    print("\n--- FEATURE SELECTION ---")

    # Combine two independent feature-ranking methods
    mi_rank = mi_df.copy()
    rf_rank = importance_df.copy()

    mi_rank["MI_Rank"] = mi_rank[
        "Mutual Information"
    ].rank(ascending=False)

    rf_rank["RF_Rank"] = rf_rank[
        "Importance"
    ].rank(ascending=False)

    combined = mi_rank[
        ["Feature", "Mutual Information", "MI_Rank"]
    ].merge(
        rf_rank[["Feature", "Importance", "RF_Rank"]],
        on="Feature"
    )

    combined["Average_Rank"] = (
        combined["MI_Rank"] + combined["RF_Rank"]
    ) / 2

    combined = combined.sort_values(
        "Average_Rank"
    )

    combined.to_csv(
        REPORT_DIR / "combined_feature_ranking.csv",
        index=False
    )

    selected_features = combined.head(15)["Feature"].tolist()

    with open(
        REPORT_DIR / "selected_features.json",
        "w"
    ) as file:

        json.dump(selected_features, file, indent=4)

    print("\nSelected top 15 features:")

    for feature in selected_features:
        print("-", feature)

    return selected_features


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print(" HEALTHPREDICT AI - FEATURE ENGINEERING")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_data()

    # Feature engineering
    X_train_eng, X_test_eng = save_engineered_features(
        X_train, X_test
    )

    # Feature analysis on original training features
    calculate_vif(X_train)

    mi_df = mutual_information_analysis(
        X_train, y_train
    )

    importance_df = random_forest_importance(
        X_train, y_train
    )

    # PCA experiment on original features
    perform_pca(X_train, X_test)

    # Combined feature ranking
    select_features(mi_df, importance_df)

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
