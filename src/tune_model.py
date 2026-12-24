
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_training_data():
    """Load training data only. Do not use the test set for tuning."""
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(
        PROCESSED_DIR / "y_train.csv"
    ).squeeze().astype(int)

    return X_train, y_train


def create_search_spaces(y_train):
    """Define models and hyperparameter combinations."""

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    models = {
        "Support Vector Machine": {
            "estimator": SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=42
            ),
            "params": {
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__gamma": [
                    "scale", 0.01, 0.1, 1
                ]
            }
        },

        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                solver="liblinear",
                random_state=42
            ),
            "params": {
                "classifier__C": [
                    0.01, 0.1, 1, 10, 100
                ]

            }
        },

        "Random Forest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 5, 10],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [1, 2]
            }
        },

        "XGBoost": {
            "estimator": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=(
                    negative_count / positive_count
                ),
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "classifier__n_estimators": [200, 300],
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [
                    0.03, 0.05, 0.1
                ]
            }
        }
    }

    return models


def tune_models(X_train, y_train):
    """Tune each model using stratified cross-validation."""

    model_spaces = create_search_spaces(y_train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    tuned_models = {}
    results = []

    for model_name, config in model_spaces.items():

        print("\n" + "=" * 60)
        print("Tuning:", model_name)
        print("=" * 60)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", config["estimator"])
        ])

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            scoring="recall",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=1,
            return_train_score=False
        )

        grid_search.fit(X_train, y_train)

        tuned_models[model_name] = grid_search.best_estimator_

        results.append({
            "Model": model_name,
            "Best CV Recall": grid_search.best_score_,
            "Best Parameters": str(grid_search.best_params_)
        })

        print("\nBest CV Recall:", round(
            grid_search.best_score_, 4
        ))
        print("Best Parameters:", grid_search.best_params_)

    return tuned_models, pd.DataFrame(results)


def save_tuning_results(tuned_models, results_df):
    """Save tuned models and comparison reports."""

    results_df = results_df.sort_values(
        by="Best CV Recall",
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        REPORTS_DIR / "hyperparameter_tuning_results.csv",
        index=False
    )

    joblib.dump(
        tuned_models,
        MODELS_DIR / "tuned_models.joblib"
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = tuned_models[best_name]

    joblib.dump(
        best_model,
        MODELS_DIR / "best_tuned_model.joblib"
    )

    best_info = {
        "best_model": best_name,
        "best_cv_recall": float(
            results_df.iloc[0]["Best CV Recall"]
        ),
        "best_parameters": tuned_models[
            best_name
        ].get_params()
    }

    # Convert parameter values to JSON-friendly values.
    best_info["best_parameters"] = {
        key: str(value)
        for key, value in best_info[
            "best_parameters"
        ].items()
        if key.startswith("classifier__")
    }

    with open(
        REPORTS_DIR / "best_tuned_model.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(best_info, file, indent=4)

    return results_df, best_name


def main():
    print("=" * 60)
    print("HEALTHPREDICT AI - HYPERPARAMETER TUNING")
    print("=" * 60)

    X_train, y_train = load_training_data()

    print("\nTraining data shape:", X_train.shape)
    print("Training target distribution:")
    print(y_train.value_counts())

    tuned_models, results_df = tune_models(
        X_train,
        y_train
    )

    results_df, best_name = save_tuning_results(
        tuned_models,
        results_df
    )

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBest tuned model:", best_name)
    print("\nSaved files:")
    print("models/tuned_models.joblib")
    print("models/best_tuned_model.joblib")
    print("reports/hyperparameter_tuning_results.csv")
    print("reports/best_tuned_model.json")

    print("\nHyperparameter tuning completed successfully!")


if __name__ == "__main__":
    main()
