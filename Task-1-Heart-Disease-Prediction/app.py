from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "heart_disease_pipeline_py312.joblib"
EVALUATION_PATH = BASE_DIR / "results" / "model_evaluation_py312.csv"

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


st.title("❤️ Heart Disease Prediction")
st.write(
    "An interactive machine learning demonstration using "
    "Logistic Regression and the UCI Heart Disease dataset."
)

st.warning(
    "Educational demonstration only. This application is not a "
    "medical diagnostic tool and must not be used to make healthcare decisions."
)

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


st.subheader("Enter Patient Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (years)", 29, 77, 55)

        sex_options = {
            "Female": 0,
            "Male": 1
        }
        sex_label = st.selectbox("Sex", list(sex_options.keys()))
        sex = sex_options[sex_label]

        cp_options = {
            "Typical angina": 1,
            "Atypical angina": 2,
            "Non-anginal pain": 3,
            "Asymptomatic": 4
        }
        cp_label = st.selectbox("Chest pain type", list(cp_options.keys()))
        cp = cp_options[cp_label]

        trestbps = st.slider(
            "Resting blood pressure (mm Hg)", 94, 200, 130
        )

        chol = st.slider(
            "Serum cholesterol (mg/dl)", 126, 564, 240
        )

        fbs_label = st.selectbox(
            "Fasting blood sugar > 120 mg/dl",
            ["No", "Yes"]
        )
        fbs = 1 if fbs_label == "Yes" else 0

        restecg_options = {
            "Normal": 0,
            "ST-T wave abnormality": 1,
            "Left ventricular hypertrophy": 2
        }
        restecg_label = st.selectbox(
            "Resting ECG results", list(restecg_options.keys())
        )
        restecg = restecg_options[restecg_label]

    with col2:
        thalach = st.slider(
            "Maximum heart rate achieved", 71, 202, 150
        )

        exang_label = st.selectbox(
            "Exercise-induced angina", ["No", "Yes"]
        )
        exang = 1 if exang_label == "Yes" else 0

        oldpeak = st.slider(
            "ST depression (oldpeak)", 0.0, 6.2, 1.0, 0.1
        )

        slope_options = {
            "Upsloping": 1,
            "Flat": 2,
            "Downsloping": 3
        }
        slope_label = st.selectbox(
            "Slope of peak exercise ST segment",
            list(slope_options.keys())
        )
        slope = slope_options[slope_label]

        ca = st.selectbox(
            "Number of major vessels (0–3)",
            [0, 1, 2, 3]
        )

        thal_options = {
            "Normal": 3,
            "Fixed defect": 6,
            "Reversible defect": 7
        }
        thal_label = st.selectbox(
            "Thalassemia result", list(thal_options.keys())
        )
        thal = thal_options[thal_label]

    submitted = st.form_submit_button(
        "Predict",
        use_container_width=True
    )


if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    try:
        prediction = int(model.predict(input_data)[0])
        score = float(model.predict_proba(input_data)[0][1])

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                "The model predicts the positive class "
                "(heart disease present in the dataset label)."
            )
        else:
            st.success(
                "The model predicts the negative class "
                "(no heart disease in the dataset label)."
            )

        st.metric(
            "Model score for positive class",
            f"{score:.2%}"
        )

        st.caption(
            "This score is a model output, not a clinically validated "
            "measure of an individual's medical risk."
        )

        with st.expander("View submitted input data"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")


st.divider()
st.subheader("Model Evaluation")

if EVALUATION_PATH.exists():
    evaluation = pd.read_csv(EVALUATION_PATH)

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Specificity",
        "Balanced Accuracy",
        "ROC-AUC",
        "Average Precision",
    ]

    available_metrics = [
        column for column in metric_columns
        if column in evaluation.columns
    ]

    for _, row in evaluation.iterrows():
        st.markdown(f"#### {row['Model']}")
        metric_grid = st.columns(4)

        for index, metric in enumerate(available_metrics):
            value = float(row[metric])
            with metric_grid[index % 4]:
                st.metric(metric, f"{value:.2%}")
else:
    st.info("Evaluation results are not available yet.")

st.caption(
    "Dataset: UCI Heart Disease (Cleveland) | "
    "Model: Logistic Regression | "
    "Project: Growfinix Machine Learning Internship"
)
