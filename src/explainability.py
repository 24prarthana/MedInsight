
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.inspection import permutation_importance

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
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

if isinstance(model, dict):
    model = next(
        value for value in model.values()
        if hasattr(value, "predict")
    )

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Use small samples to keep SHAP computation manageable.
background = X_train.sample(
    n=min(40, len(X_train)),
    random_state=42
)

explain_data = X_test.sample(
    n=min(30, len(X_test)),
    random_state=42
)

print("Training data:", X_train.shape)
print("Explanation sample:", explain_data.shape)

# --------------------------------------------------
# 3. PERMUTATION FEATURE IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="recall",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean,
    "Standard Deviation": importance.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "permutation_feature_importance.csv",
    index=False
)

# Feature importance graph
plt.figure(figsize=(10, 8))

top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Mean decrease in recall")
plt.title("Top 15 Features - Permutation Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "permutation_feature_importance.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 4. SHAP EXPLAINABILITY
# --------------------------------------------------

print("\nCalculating SHAP values...")
print("This may take a few minutes.")

background_array = background.to_numpy()
explain_array = explain_data.to_numpy()

def predict_malignant(data):
    data = pd.DataFrame(
        data,
        columns=X_train.columns
    )
    return model.predict_proba(data)[:, 1]

explainer = shap.KernelExplainer(
    predict_malignant,
    background_array
)

shap_values = explainer.shap_values(
    explain_array,
    nsamples=100
)

# Handle different SHAP output formats.
if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

# --------------------------------------------------
# 5. SHAP SUMMARY PLOT
# --------------------------------------------------

print("\nGenerating SHAP summary plot...")

shap.summary_plot(
    shap_values,
    explain_data,
    show=False,
    max_display=15
)

plt.title("SHAP Feature Impact - Malignant Prediction")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 6. SHAP FEATURE IMPORTANCE BAR PLOT
# --------------------------------------------------

print("Generating SHAP feature importance...")

shap.summary_plot(
    shap_values,
    explain_data,
    plot_type="bar",
    show=False,
    max_display=15
)

plt.title("SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. SAVE SHAP VALUES
# --------------------------------------------------

shap_df = pd.DataFrame(
    shap_values,
    columns=X_train.columns
)

shap_df.to_csv(
    REPORT_DIR / "shap_values.csv",
    index=False
)

# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\nExplainability analysis completed!")

print("\nGenerated files:")
print("- reports/permutation_feature_importance.csv")
print("- reports/shap_values.csv")
print("- reports/figures/permutation_feature_importance.png")
print("- reports/figures/shap_summary.png")
print("- reports/figures/shap_feature_importance.png")
