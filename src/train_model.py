
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

def create_models(y_train):

    positive_count = (y_train == 1).sum()
    negative_count = (y_train == 0).sum()

    scale_pos_weight = negative_count / positive_count

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance"
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        )
    }

    return models


# --------------------------------------------------
# CREATE PIPELINES
# --------------------------------------------------

def create_pipeline(model):

    pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("classifier", model)

    ])

    return pipeline


# --------------------------------------------------
# MODEL TRAINING AND CROSS VALIDATION
# --------------------------------------------------

def train_models(X_train, y_train):

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND CROSS VALIDATION")
    print("=" * 60)

    models = create_models(y_train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    trained_models = {}
    results = []

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        pipeline = create_pipeline(model)

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )

        # Fit final pipeline on the complete training set
        pipeline.fit(X_train, y_train)

        trained_models[model_name] = pipeline

        result = {
            "Model": model_name,

            "Accuracy": np.mean(
                cv_results["test_accuracy"]
            ),

            "Precision": np.mean(
                cv_results["test_precision"]
            ),

            "Recall": np.mean(
                cv_results["test_recall"]
            ),

            "F1 Score": np.mean(
                cv_results["test_f1"]
            ),

            "ROC AUC": np.mean(
                cv_results["test_roc_auc"]
            )
        }

        results.append(result)

        print(
            f"Accuracy : {result['Accuracy']:.4f}"
        )

        print(
            f"Precision: {result['Precision']:.4f}"
        )

        print(
            f"Recall   : {result['Recall']:.4f}"
        )

        print(
            f"F1 Score : {result['F1 Score']:.4f}"
        )

        print(
            f"ROC AUC  : {result['ROC AUC']:.4f}"
        )

    results_df = pd.DataFrame(results)

    # Sort using recall as primary metric
    results_df = results_df.sort_values(
        by=["Recall", "ROC AUC", "Precision"],
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Save all fitted models and feature names
    joblib.dump(
        {
            "models": trained_models,
            "feature_names": X_train.columns.tolist()
        },
        MODEL_DIR / "all_models.joblib"
    )

    # Select provisional winner using cross-validation recall
    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    with open(
        MODEL_DIR / "best_model_info.json",
        "w"
    ) as file:

        json.dump(
            {
                "model_name": best_model_name,
                "selection_metric": "5-fold CV recall",
                "cv_recall": float(
                    results_df.iloc[0]["Recall"]
                )
            },
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nProvisional best model:", best_model_name)

    return trained_models, results_df, best_model_name


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("       HEALTHPREDICT AI - MODEL TRAINING")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_data()

    print("\nTraining dataset:", X_train.shape)
    print("Testing dataset:", X_test.shape)

    trained_models, results, best_model = train_models(
        X_train,
        y_train
    )

    print("\nAll models trained successfully!")

    print("\nSaved files:")
    print("models/all_models.joblib")
    print("models/best_model.joblib")
    print("models/best_model_info.json")
    print("reports/model_comparison.csv")


if __name__ == "__main__":
    main()
