
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_tuned_model.joblib"
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD MODEL AND TEST DATA
# --------------------------------------------------

print("\nLoading tuned model...")

model = joblib.load(MODEL_PATH)

# Handle either a saved estimator or a dictionary
# containing the estimator.
if isinstance(model, dict):
    estimator = next(
        (value for value in model.values()
         if hasattr(value, "predict")),
        None
    )

    if estimator is None:
        raise ValueError(
            "Could not find a trained estimator in the saved model."
        )

    model = estimator

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("Test data shape:", X_test.shape)
print("Model loaded successfully.")

# --------------------------------------------------
# 3. MAKE PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# Get scores for ROC-AUC.
if hasattr(model, "predict_proba"):
    y_scores = model.predict_proba(X_test)[:, 1]
elif hasattr(model, "decision_function"):
    y_scores = model.decision_function(X_test)
else:
    raise ValueError(
        "The model does not support probability or decision scores."
    )

# --------------------------------------------------
# 4. CALCULATE EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_scores)

metrics = {
    "Model": "Tuned Support Vector Machine",
    "Accuracy": round(accuracy, 4),
    "Precision": round(precision, 4),
    "Recall": round(recall, 4),
    "F1 Score": round(f1, 4),
    "ROC AUC": round(roc_auc, 4)
}

print("\n========== FINAL TEST RESULTS ==========")

for metric, value in metrics.items():
    print(f"{metric}: {value}")

# Save metrics
metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    REPORT_DIR / "final_model_metrics.csv",
    index=False
)

with open(REPORT_DIR / "final_model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# --------------------------------------------------
# 5. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Benign", "Malignant"],
    output_dict=True,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    )
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "classification_report.csv"
)

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("Confusion Matrix - Tuned SVM")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 7. ROC CURVE
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_scores)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Tuned SVM (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Tuned SVM")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "Actual Diagnosis": y_test.values,
    "Predicted Diagnosis": y_pred,
    "Prediction Correct": (y_test.values == y_pred)
})

predictions_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nEvaluation files saved successfully!")

print("\nGenerated files:")
print("- reports/final_model_metrics.csv")
print("- reports/final_model_metrics.json")
print("- reports/classification_report.csv")
print("- reports/test_predictions.csv")
print("- reports/figures/confusion_matrix.png")
print("- reports/figures/roc_curve.png")

print("\nFinal model evaluation completed successfully!")
