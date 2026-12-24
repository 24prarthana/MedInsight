
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Visualization settings
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["font.size"] = 10


def load_data():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded:", df.shape)

    return df


def statistical_analysis(df):

    print("\n" + "=" * 55)
    print("STATISTICAL ANALYSIS")
    print("=" * 55)

    summary = df.describe().T

    summary.to_csv(
        FIGURE_DIR.parent / "statistical_summary.csv"
    )

    print("\nStatistical Summary:")
    print(summary)

    print("\nDiagnosis counts:")
    print(df["diagnosis"].value_counts())

    print("\nDiagnosis percentages:")
    print(
        df["diagnosis"].value_counts(normalize=True) * 100
    )


def diagnosis_distribution(df):

    plt.figure(figsize=(9, 6))

    ax = sns.countplot(
        data=df,
        x="diagnosis",
        hue="diagnosis",
        palette=["#36A2EB", "#FF6384"],
        legend=False
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Benign", "Malignant"])

    plt.title(
        "Breast Cancer Diagnosis Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Diagnosis")
    plt.ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "diagnosis_distribution.png",
        dpi=300
    )

    plt.close()


def correlation_analysis(df):

    numeric_df = df.select_dtypes(include=np.number)

    correlation = numeric_df.corr()

    # Save correlation matrix
    correlation.to_csv(
        FIGURE_DIR.parent / "correlation_matrix.csv"
    )

    # Select 15 features most correlated with diagnosis
    target_corr = correlation["diagnosis"].drop("diagnosis")

    top_features = (
        target_corr.abs()
        .sort_values(ascending=False)
        .head(15)
        .index
        .tolist()
    )

    selected_columns = top_features + ["diagnosis"]

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation.loc[selected_columns, selected_columns],
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title(
        "Top 15 Features - Correlation Heatmap",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("\nTop features correlated with diagnosis:")
    print(target_corr.abs().sort_values(ascending=False).head(10))


def feature_distributions(df):

    target_corr = (
        df.corr(numeric_only=True)["diagnosis"]
        .drop("diagnosis")
        .abs()
        .sort_values(ascending=False)
    )

    selected_features = target_corr.head(6).index

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    for ax, feature in zip(axes.flat, selected_features):

        sns.histplot(
            data=df,
            x=feature,
            hue="diagnosis",
            kde=True,
            element="step",
            stat="density",
            common_norm=False,
            ax=ax
        )

        ax.set_title(feature.replace("_", " ").title())

    plt.suptitle(
        "Distribution of Important Features by Diagnosis",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "feature_distributions.png",
        dpi=300
    )

    plt.close()


def outlier_analysis(df):

    target_corr = (
        df.corr(numeric_only=True)["diagnosis"]
        .drop("diagnosis")
        .abs()
        .sort_values(ascending=False)
    )

    selected_features = target_corr.head(6).index

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    for ax, feature in zip(axes.flat, selected_features):

        sns.boxplot(
            data=df,
            x="diagnosis",
            y=feature,
            hue="diagnosis",
            palette=["#36A2EB", "#FF6384"],
            legend=False,
            ax=ax
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Benign", "Malignant"])
        ax.set_title(feature.replace("_", " ").title())

    plt.suptitle(
        "Outlier Analysis of Important Features",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "outlier_analysis.png",
        dpi=300
    )

    plt.close()


def feature_relationship_analysis(df):

    target_corr = (
        df.corr(numeric_only=True)["diagnosis"]
        .drop("diagnosis")
        .abs()
        .sort_values(ascending=False)
    )

    selected_features = target_corr.head(4).index

    sns.pairplot(
        df,
        vars=selected_features,
        hue="diagnosis",
        corner=True,
        plot_kws={"alpha": 0.5, "s": 20}
    )

    plt.savefig(
        FIGURE_DIR / "feature_relationships.png",
        dpi=250
    )

    plt.close("all")


def main():

    print("=" * 55)
    print("       HEALTHPREDICT AI - EDA")
    print("=" * 55)

    df = load_data()

    statistical_analysis(df)

    diagnosis_distribution(df)

    correlation_analysis(df)

    feature_distributions(df)

    outlier_analysis(df)

    feature_relationship_analysis(df)

    print("\n" + "=" * 55)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("Visualizations saved in reports/figures/")
    print("=" * 55)


if __name__ == "__main__":
    main()
