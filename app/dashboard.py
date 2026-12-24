
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MedInsight",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_tuned_model.joblib"
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# --------------------------------------------------
# DARK THEME CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #080D18;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #263449;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #E2E8F0;
}

.subtitle {
    color: #94A3B8;
    font-size: 15px;
}

.metric-card {
    background: #111C2E;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.metric-label {
    color: #94A3B8;
    font-size: 14px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 27px;
    font-weight: 700;
}

.section-title {
    color: #E2E8F0;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}

.stButton button {
    background: #7C3AED;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton button:hover {
    background: #6D28D9;
    color: white;
}

div[data-testid="stMetric"] {
    background: #111C2E;
    border: 1px solid #263449;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_model():
    loaded = joblib.load(MODEL_PATH)

    if isinstance(loaded, dict):
        loaded = next(
            value for value in loaded.values()
            if hasattr(value, "predict")
        )

    return loaded


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_DIR / "cleaned_data.csv")

    metrics_path = REPORT_DIR / "final_model_metrics.json"

    if metrics_path.exists():
        with open(metrics_path, "r") as file:
            metrics = json.load(file)
    else:
        metrics = {}

    importance_path = (
        REPORT_DIR / "permutation_feature_importance.csv"
    )

    if importance_path.exists():
        importance = pd.read_csv(importance_path)
    else:
        importance = pd.DataFrame()

    return data, metrics, importance


try:
    model = load_model()
    data, metrics, importance = load_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("# 🧬 MedInsight")
st.sidebar.caption("Machine Learning Research Dashboard")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Prediction",
        "Model Analytics",
        "Explainability",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Model:** Tuned Support Vector Machine"
)

st.sidebar.markdown(
    "**Dataset:** Breast Cancer Wisconsin"
)



# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.markdown(
        '<div class="main-title">MedInsight</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Intelligent machine learning research and analytics platform'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    performance = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1 Score", "F1 Score"),
        ("ROC AUC", "ROC AUC")
    ]

    for column, (label, key) in zip(
        [col1, col2, col3, col4, col5],
        performance
    ):
        value = metrics.get(key)

        if isinstance(value, (int, float)):
            column.metric(label, f"{value * 100:.2f}%")
        else:
            column.metric(label, "N/A")

    st.divider()

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(data)
    malignant = int((data["diagnosis"] == 1).sum())
    benign = int((data["diagnosis"] == 0).sum())

    a, b, c = st.columns(3)

    a.metric("Total Records", f"{total_records:,}")
    b.metric("Benign Records", f"{benign:,}")
    c.metric("Malignant Records", f"{malignant:,}")

    left, right = st.columns(2)

    with left:
        st.subheader("Diagnosis Distribution")

        diagnosis_data = pd.DataFrame({
            "Diagnosis": ["Benign", "Malignant"],
            "Count": [benign, malignant]
        })

        fig = px.pie(
            diagnosis_data,
            names="Diagnosis",
            values="Count",
            hole=0.55,
            title="Dataset Diagnosis Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Dataset Preview")
        st.dataframe(
            data.head(10),
            use_container_width=True
        )

# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif page == "Prediction":

    st.title("AI Prediction")

    st.write(
        "Enter the 30 numerical measurements to generate "
        "an educational model prediction."
    )

    feature_data = data.drop(
        columns=["diagnosis"],
        errors="ignore"
    )

    feature_data = feature_data.select_dtypes(
        include=np.number
    )

    feature_names = list(feature_data.columns)

    st.info(
        "The default values are dataset medians. "
        "Replace them with measurements from a compatible "
        "dataset if you are testing the model."
    )

    input_values = {}

    with st.form("prediction_form"):

        st.subheader("Measurement Inputs")

        for start in range(0, len(feature_names), 3):

            columns = st.columns(3)

            for column, feature in zip(
                columns,
                feature_names[start:start + 3]
            ):

                median_value = float(
                    feature_data[feature].median()
                )

                minimum = float(
                    feature_data[feature].min()
                )

                maximum = float(
                    feature_data[feature].max()
                )

                with column:
                    input_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=median_value,
                        format="%.5f",
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        try:
            prediction = int(model.predict(input_df)[0])

            if hasattr(model, "predict_proba"):
                score = float(
                    model.predict_proba(input_df)[0][1]
                )
                score_label = "Model score for malignant class"
            else:
                score = None
                score_label = ""

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "Model classification: MALIGNANT"
                )

            else:

                st.success(
                    "Model classification: BENIGN"
                )

            if score is not None:
                st.metric(
                    score_label,
                    f"{score * 100:.2f}%"
                )

            st.warning(
                "This is an educational machine learning output, "
                "not a medical diagnosis. Do not use this result "
                "to make healthcare decisions."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# MODEL ANALYTICS PAGE
# --------------------------------------------------

elif page == "Model Analytics":

    st.title("Model Analytics")

    st.write(
        "Evaluation results from the unseen test dataset."
    )

    if metrics:

        metric_df = pd.DataFrame(
            [
                {
                    "Metric": key,
                    "Score": value
                }
                for key, value in metrics.items()
                if key != "Model"
            ]
        )

        metric_df["Percentage"] = (
            metric_df["Score"] * 100
        ).round(2)

        st.dataframe(
            metric_df,
            use_container_width=True
        )

        fig = px.bar(
            metric_df,
            x="Metric",
            y="Percentage",
            text="Percentage",
            title="Final Model Performance"
        )

        fig.update_layout(
            template="plotly_dark",
            yaxis_title="Score (%)",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("Evaluation metrics have not been generated.")

    st.subheader("Confusion Matrix")

    confusion_path = FIGURE_DIR / "confusion_matrix.png"

    if confusion_path.exists():
        st.image(
            str(confusion_path),
            use_container_width=True
        )
    else:
        st.info("Confusion matrix image not found.")

    st.subheader("ROC Curve")

    roc_path = FIGURE_DIR / "roc_curve.png"

    if roc_path.exists():
        st.image(
            str(roc_path),
            use_container_width=True
        )
    else:
        st.info("ROC curve image not found.")

# --------------------------------------------------
# EXPLAINABILITY PAGE
# --------------------------------------------------

elif page == "Explainability":

    st.title("Model Explainability")

    st.write(
        "Explore which features influenced model performance "
        "and how the model behaves."
    )

    if not importance.empty:

        st.subheader("Permutation Feature Importance")

        top_features = importance.head(15).sort_values(
            "Importance"
        )

        fig = px.bar(
            top_features,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Influential Features"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            importance,
            use_container_width=True
        )

    else:
        st.info("Feature importance results not found.")

    st.subheader("SHAP Summary")

    shap_path = FIGURE_DIR / "shap_summary.png"

    if shap_path.exists():
        st.image(
            str(shap_path),
            use_container_width=True
        )
    else:
        st.info("SHAP summary image not found.")

    st.subheader("SHAP Feature Importance")

    shap_bar_path = (
        FIGURE_DIR / "shap_feature_importance.png"
    )

    if shap_bar_path.exists():
        st.image(
            str(shap_bar_path),
            use_container_width=True
        )
    else:
        st.info("SHAP feature importance image not found.")

# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.title("About MedInsight")

    st.markdown("""
    ### Project Overview

    MedInsight is an end-to-end machine learning
    research and portfolio project based on the
    Breast Cancer Wisconsin Diagnostic Dataset.

    ### Technologies Used

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Support Vector Machine
    - SHAP
    - Matplotlib and Seaborn
    - Plotly
    - Streamlit

    ### Machine Learning Workflow

    1. Data preprocessing
    2. Exploratory data analysis
    3. Feature engineering
    4. Model training
    5. Hyperparameter tuning
    6. Model evaluation
    7. Model explainability
    8. Interactive dashboard

    ### Important Disclaimer

    This project is intended for educational and
    portfolio demonstration purposes only.

    It is not clinically validated and must not be
    used for diagnosis, screening, treatment or
    other healthcare decisions.
    """)

    st.divider()

    st.caption(
        "MedInsight | Machine Learning Portfolio Project"
    )
