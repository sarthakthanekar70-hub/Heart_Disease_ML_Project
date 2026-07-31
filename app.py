"""
==================================================================================
 Machine Learning Assignment - Streamlit Frontend
==================================================================================
 Author   : Sarthak
 College  : Zeal Polytechnic
 Branch   : Artificial Intelligence and Machine Learning
 Project  : Machine Learning Algorithms Comparison

 This single-file Streamlit application serves as the FRONTEND ONLY.
 All models are trained separately (see train_model.py) and loaded here
 using joblib from the /models directory.

 Algorithms covered:
    1. Linear Regression      -> Insurance Cost Prediction (insurance.csv)
    2. Logistic Regression    -> Heart Disease Prediction  (heart.csv)
    3. K-Nearest Neighbors     -> Heart Disease Prediction  (heart.csv)
    4. Gaussian Naive Bayes    -> Heart Disease Prediction  (heart.csv)
    5. Model Comparison        -> Static metrics table

 NOTE ON HEART.CSV SCHEMA:
    The heart.csv provided is the Kaggle "Heart Failure Prediction" dataset
    (Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG,
    MaxHR, ExerciseAngina, Oldpeak, ST_Slope, HeartDisease). It does NOT
    contain 'CA' or 'Thal' columns (those belong to the older UCI Cleveland
    dataset). This app's input form matches the ACTUAL dataset columns so
    that predictions line up correctly with models trained on this file.

 NOTE ON PREPROCESSING ASSUMPTIONS:
    Since train_model.py was created separately and not shared, this app
    assumes the standard/common preprocessing pattern for these datasets:
        - Categorical columns encoded with pandas' pd.get_dummies(drop_first=True)
        - Heart models (Logistic Regression, KNN, Naive Bayes) scaled using
          a single shared scaler.pkl (StandardScaler)
        - Linear Regression (insurance) uses encoded but UNSCALED features
    If your train_model.py encodes columns differently, update the
    `ENCODED_HEART_COLUMNS` / `ENCODED_INSURANCE_COLUMNS` lists and the
    `encode_heart_input()` / `encode_insurance_input()` functions below to
    match exactly.
==================================================================================
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==================================================================================
# PAGE CONFIGURATION
# ==================================================================================
st.set_page_config(
    page_title="Machine Learning Assignment",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================================================
# PATH CONSTANTS
# ==================================================================================
MODELS_DIR = "models"
LINEAR_REGRESSION_PATH = os.path.join(MODELS_DIR, "linear_regression.pkl")
LOGISTIC_REGRESSION_PATH = os.path.join(MODELS_DIR, "logistic_regression.pkl")
KNN_MODEL_PATH = os.path.join(MODELS_DIR, "knn_model.pkl")
NAIVE_BAYES_PATH = os.path.join(MODELS_DIR, "naive_bayes.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

# Final feature order expected by the heart-disease models AFTER
# pd.get_dummies(df, columns=[...], drop_first=True) on the original
# column order: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS,
# RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope
ENCODED_HEART_COLUMNS = [
    "Age", "Sex_M",
    "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA",
    "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG_Normal", "RestingECG_ST",
    "MaxHR", "ExerciseAngina_Y", "Oldpeak",
    "ST_Slope_Flat", "ST_Slope_Up",
]

# Final feature order expected by the Linear Regression model AFTER
# pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True)
# on the original column order: age, sex, bmi, children, smoker, region
ENCODED_INSURANCE_COLUMNS = [
    "age", "sex_male", "bmi", "children", "smoker_yes",
    "region_northwest", "region_southeast", "region_southwest",
]

# ==================================================================================
# CUSTOM CSS - PROFESSIONAL / MODERN UI
# ==================================================================================
def inject_custom_css():
    """Injects custom CSS for a polished, modern dashboard-style UI."""
    st.markdown(
        """
        <style>
            /* ---------- Global ---------- */
            html, body, [class*="css"] {
                font-family: 'Segoe UI', 'Inter', sans-serif;
            }
            .main {
                background-color: #f5f7fb;
            }

            /* ---------- Gradient Title ---------- */
            .gradient-title {
                font-size: 42px;
                font-weight: 800;
                background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0px;
                padding-bottom: 0px;
            }
            .subtitle-text {
                font-size: 17px;
                color: #5c6370;
                margin-top: 4px;
                margin-bottom: 25px;
            }

            /* ---------- Section Header ---------- */
            .section-header {
                font-size: 26px;
                font-weight: 700;
                color: #2575fc;
                border-left: 6px solid #6a11cb;
                padding-left: 12px;
                margin-top: 10px;
                margin-bottom: 20px;
            }

            /* ---------- Cards ---------- */
            .info-card {
                background: #ffffff;
                border-radius: 16px;
                padding: 24px;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
                transition: transform 0.25s ease, box-shadow 0.25s ease;
                text-align: center;
                border: 1px solid #eef0f5;
                height: 100%;
            }
            .info-card:hover {
                transform: translateY(-6px);
                box-shadow: 0 10px 24px rgba(37, 117, 252, 0.18);
            }
            .info-card h2 {
                font-size: 32px;
                margin: 4px 0;
                color: #6a11cb;
            }
            .info-card p {
                color: #6b7280;
                font-size: 15px;
                margin: 0;
            }

            /* ---------- Algorithm Pill ---------- */
            .algo-pill {
                display: inline-block;
                background: linear-gradient(90deg, #6a11cb15, #2575fc15);
                border: 1px solid #2575fc33;
                color: #2575fc;
                padding: 8px 18px;
                border-radius: 999px;
                font-weight: 600;
                margin: 6px 8px 6px 0;
                font-size: 14.5px;
            }

            /* ---------- Result Boxes ---------- */
            .result-box-danger {
                background: #fdecea;
                border-left: 6px solid #e53935;
                padding: 20px;
                border-radius: 12px;
                color: #b71c1c;
                font-weight: 600;
                font-size: 18px;
            }
            .result-box-success {
                background: #e8f8ee;
                border-left: 6px solid #2e7d32;
                padding: 20px;
                border-radius: 12px;
                color: #1b5e20;
                font-weight: 600;
                font-size: 18px;
            }

            /* ---------- Sidebar ---------- */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #1f1147 0%, #2a1a63 100%);
            }
            section[data-testid="stSidebar"] * {
                color: #f0eefc !important;
            }

            /* ---------- Buttons ---------- */
            .stButton>button {
                background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
                color: white;
                font-weight: 600;
                border: none;
                border-radius: 10px;
                padding: 10px 26px;
                transition: all 0.2s ease-in-out;
            }
            .stButton>button:hover {
                transform: scale(1.03);
                box-shadow: 0 6px 16px rgba(37, 117, 252, 0.35);
                color: white;
            }

            /* ---------- Dataframe / Table ---------- */
            .dataframe {
                border-radius: 12px !important;
                overflow: hidden;
            }

            /* ---------- Footer ---------- */
            .footer-note {
                text-align: center;
                color: #9aa1ab;
                font-size: 13px;
                margin-top: 40px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================================================================================
# MODEL / SCALER LOADING (CACHED, WITH EXCEPTION HANDLING)
# ==================================================================================
@st.cache_resource(show_spinner=False)
def load_pickle_model(path: str):
    """
    Safely loads a joblib/pickle model from disk.

    Args:
        path (str): Path to the .pkl file.

    Returns:
        The loaded model object, or None if loading failed.
    """
    try:
        if not os.path.exists(path):
            return None
        return joblib.load(path)
    except Exception:
        return None


def get_model_status_badge(model, label: str) -> str:
    """Returns a small HTML badge indicating whether a model loaded successfully."""
    if model is not None:
        return f"✅ **{label}** loaded successfully."
    return f"⚠️ **{label}** could not be found/loaded. Please check `models/` folder."


# ==================================================================================
# ENCODING HELPERS
# ==================================================================================
def encode_heart_input(raw_input: dict) -> pd.DataFrame:
    """
    Converts raw user-friendly heart disease inputs into the one-hot encoded
    feature vector expected by the trained heart-disease models.

    Args:
        raw_input (dict): Raw field values collected from the Streamlit form.

    Returns:
        pd.DataFrame: Single-row dataframe matching ENCODED_HEART_COLUMNS order.
    """
    row = {col: 0 for col in ENCODED_HEART_COLUMNS}

    # Numeric passthrough fields
    row["Age"] = raw_input["age"]
    row["RestingBP"] = raw_input["resting_bp"]
    row["Cholesterol"] = raw_input["cholesterol"]
    row["FastingBS"] = raw_input["fasting_bs"]
    row["MaxHR"] = raw_input["max_hr"]
    row["Oldpeak"] = raw_input["oldpeak"]

    # One-hot encoded fields (drop_first applied to reference category)
    if raw_input["sex"] == "Male":
        row["Sex_M"] = 1  # Female is the dropped reference category

    cp = raw_input["chest_pain"]
    if cp == "ATA":
        row["ChestPainType_ATA"] = 1
    elif cp == "NAP":
        row["ChestPainType_NAP"] = 1
    elif cp == "TA":
        row["ChestPainType_TA"] = 1
    # ASY is the dropped reference category

    ecg = raw_input["rest_ecg"]
    if ecg == "Normal":
        row["RestingECG_Normal"] = 1
    elif ecg == "ST":
        row["RestingECG_ST"] = 1
    # LVH is the dropped reference category

    if raw_input["exercise_angina"] == "Yes":
        row["ExerciseAngina_Y"] = 1  # No is the dropped reference category

    slope = raw_input["st_slope"]
    if slope == "Flat":
        row["ST_Slope_Flat"] = 1
    elif slope == "Up":
        row["ST_Slope_Up"] = 1
    # Down is the dropped reference category

    return pd.DataFrame([row], columns=ENCODED_HEART_COLUMNS)


def encode_insurance_input(raw_input: dict) -> pd.DataFrame:
    """
    Converts raw user-friendly insurance inputs into the one-hot encoded
    feature vector expected by the trained Linear Regression model.

    Args:
        raw_input (dict): Raw field values collected from the Streamlit form.

    Returns:
        pd.DataFrame: Single-row dataframe matching ENCODED_INSURANCE_COLUMNS order.
    """
    row = {col: 0 for col in ENCODED_INSURANCE_COLUMNS}

    row["age"] = raw_input["age"]
    row["bmi"] = raw_input["bmi"]
    row["children"] = raw_input["children"]

    if raw_input["sex"] == "Male":
        row["sex_male"] = 1  # Female is the dropped reference category

    if raw_input["smoker"] == "Yes":
        row["smoker_yes"] = 1  # No is the dropped reference category

    region = raw_input["region"]
    if region == "Northwest":
        row["region_northwest"] = 1
    elif region == "Southeast":
        row["region_southeast"] = 1
    elif region == "Southwest":
        row["region_southwest"] = 1
    # Northeast is the dropped reference category

    return pd.DataFrame([row], columns=ENCODED_INSURANCE_COLUMNS)


def validate_positive(value, field_name: str) -> bool:
    """Validates that a numeric field is non-negative; shows an error if not."""
    if value is None or value < 0:
        st.error(f"⚠️ '{field_name}' must be a valid non-negative number.")
        return False
    return True


# ==================================================================================
# SIDEBAR NAVIGATION
# ==================================================================================
def render_sidebar() -> str:
    """Renders the sidebar navigation menu and returns the selected page."""
    with st.sidebar:
        st.markdown("## 🤖 ML Assignment")
        st.markdown("---")
        page = st.radio(
            label="Navigate",
            options=[
                "🏠 Home",
                "📈 Linear Regression",
                "❤️ Logistic Regression",
                "🤖 KNN",
                "🧠 Naive Bayes",
                "📊 Model Comparison",
                "ℹ️ About",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("Zeal Polytechnic | AIML Branch")
    return page


# ==================================================================================
# HOME PAGE
# ==================================================================================
def render_home_page():
    st.markdown('<div class="gradient-title">Machine Learning Assignment</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">A professional dashboard showcasing four core '
        'Machine Learning algorithms — trained, evaluated, and deployed with Streamlit.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Developed using")
    st.markdown(
        """
        <span class="algo-pill">✔ Linear Regression</span>
        <span class="algo-pill">✔ Logistic Regression</span>
        <span class="algo-pill">✔ KNN</span>
        <span class="algo-pill">✔ Gaussian Naive Bayes</span>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Project Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    stat_cards = [
        (col1, "4", "Number of Models"),
        (col2, "2", "Datasets Used"),
        (col3, "Live", "Prediction System"),
        (col4, "Sarthak", "Developer"),
    ]
    for col, value, label in stat_cards:
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <h2>{value}</h2>
                    <p>{label}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="section-header">What This App Does</div>', unsafe_allow_html=True)
    colA, colB = st.columns(2)
    with colA:
        st.markdown(
            """
            - 📈 **Linear Regression** predicts insurance charges based on personal attributes.
            - ❤️ **Logistic Regression** classifies the presence of heart disease.
            - 🤖 **KNN** performs the same heart-disease classification using distance-based learning.
            """
        )
    with colB:
        st.markdown(
            """
            - 🧠 **Naive Bayes** applies probabilistic classification for heart disease.
            - 📊 **Model Comparison** benchmarks classifiers on Accuracy, Precision, Recall & F1.
            - 🗂️ All models are pre-trained and loaded instantly via Joblib.
            """
        )

    st.markdown(
        '<div class="footer-note">Machine Learning Algorithms Comparison | '
        'Zeal Polytechnic | AIML | Third Year Diploma</div>',
        unsafe_allow_html=True,
    )


# ==================================================================================
# LINEAR REGRESSION PAGE — INSURANCE COST PREDICTION
# ==================================================================================
def render_linear_regression_page():
    st.markdown('<div class="gradient-title">Insurance Cost Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">Predict medical insurance charges using Linear Regression, '
        'trained on <code>insurance.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    model = load_pickle_model(LINEAR_REGRESSION_PATH)
    st.caption(get_model_status_badge(model, "Linear Regression Model"))
    st.divider()

    st.markdown('<div class="section-header">Enter Applicant Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
        sex = st.selectbox("Sex", ["Male", "Female"])
    with col2:
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        children = st.slider("Number of Children", min_value=0, max_value=10, value=0)
    with col3:
        smoker = st.selectbox("Smoker", ["Yes", "No"])
        region = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔮 Predict Insurance Charges", use_container_width=False):
        if not validate_positive(age, "Age") or not validate_positive(bmi, "BMI"):
            return

        if model is None:
            st.error("❌ Could not load the Linear Regression model. Please verify `models/linear_regression.pkl` exists.")
            return

        try:
            raw_input = {
                "age": age,
                "bmi": bmi,
                "children": children,
                "sex": sex,
                "smoker": smoker,
                "region": region,
            }
            input_df = encode_insurance_input(raw_input)
            prediction = model.predict(input_df)[0]

            st.success(f"💰 Predicted Insurance Charges: **${prediction:,.2f}**")
        except Exception as e:
            st.error(f"❌ Prediction failed. Please verify the model's expected input schema. Details: {e}")


# ==================================================================================
# SHARED HEART DISEASE INPUT FORM (used by Logistic Regression, KNN, Naive Bayes)
# ==================================================================================
def render_heart_input_form(form_key_prefix: str) -> dict:
    """Renders the shared heart-disease input fields and returns collected raw values."""
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45, step=1, key=f"{form_key_prefix}_age")
        sex = st.selectbox("Sex", ["Male", "Female"], key=f"{form_key_prefix}_sex")
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA (Atypical Angina)", "NAP (Non-Anginal Pain)", "ASY (Asymptomatic)", "TA (Typical Angina)"],
            key=f"{form_key_prefix}_cp",
        )
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=60, max_value=250, value=120, key=f"{form_key_prefix}_bp")

    with col2:
        cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=700, value=200, key=f"{form_key_prefix}_chol")
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"], key=f"{form_key_prefix}_fbs")
        rest_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"], key=f"{form_key_prefix}_ecg")
        max_hr = st.slider("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150, key=f"{form_key_prefix}_hr")

    with col3:
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"], key=f"{form_key_prefix}_exang")
        oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=-3.0, max_value=7.0, value=0.0, step=0.1, key=f"{form_key_prefix}_oldpeak")
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"], key=f"{form_key_prefix}_slope")

    return {
        "age": age,
        "sex": sex,
        "chest_pain": chest_pain.split(" ")[0],  # extract short code e.g. "ATA"
        "resting_bp": resting_bp,
        "cholesterol": cholesterol,
        "fasting_bs": 1 if fasting_bs == "Yes" else 0,
        "rest_ecg": rest_ecg,
        "max_hr": max_hr,
        "exercise_angina": exercise_angina,
        "oldpeak": oldpeak,
        "st_slope": st_slope,
    }


def display_heart_prediction_result(prediction, probability):
    """Displays the heart-disease prediction result with a colored box + probability."""
    col1, col2 = st.columns([2, 1])

    with col1:
        if prediction == 1:
            st.markdown(
                '<div class="result-box-danger">🚨 Heart Disease Detected</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-box-success">✅ Healthy — No Heart Disease Detected</div>',
                unsafe_allow_html=True,
            )

    with col2:
        if probability is not None:
            st.metric("Prediction Confidence", f"{probability * 100:.2f}%")

    if probability is not None:
        st.info(f"ℹ️ Model estimated a **{probability * 100:.2f}%** probability for the predicted class.")


# ==================================================================================
# LOGISTIC REGRESSION PAGE — HEART DISEASE
# ==================================================================================
def render_logistic_regression_page():
    st.markdown(
        '<div class="gradient-title">Heart Disease Prediction using Logistic Regression</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle-text">Classifies the presence of heart disease using a trained '
        'Logistic Regression model on <code>heart.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    model = load_pickle_model(LOGISTIC_REGRESSION_PATH)
    scaler = load_pickle_model(SCALER_PATH)
    st.caption(get_model_status_badge(model, "Logistic Regression Model"))
    st.caption(get_model_status_badge(scaler, "Scaler"))
    st.divider()

    st.markdown('<div class="section-header">Enter Patient Details</div>', unsafe_allow_html=True)
    raw_input = render_heart_input_form("logreg")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict", key="logreg_predict"):
        if model is None or scaler is None:
            st.error("❌ Model or scaler could not be loaded. Please verify files inside `models/`.")
            return
        try:
            input_df = encode_heart_input(raw_input)
            scaled_input = scaler.transform(input_df)
            prediction = model.predict(scaled_input)[0]
            probability = (
                model.predict_proba(scaled_input)[0][int(prediction)]
                if hasattr(model, "predict_proba")
                else None
            )
            display_heart_prediction_result(prediction, probability)
        except Exception as e:
            st.error(f"❌ Prediction failed. Please verify the model's expected input schema. Details: {e}")


# ==================================================================================
# KNN PAGE — HEART DISEASE
# ==================================================================================
def render_knn_page():
    st.markdown('<div class="gradient-title">Heart Disease Prediction using KNN</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">Classifies heart disease presence using the K-Nearest '
        'Neighbors algorithm on <code>heart.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    model = load_pickle_model(KNN_MODEL_PATH)
    scaler = load_pickle_model(SCALER_PATH)
    st.caption(get_model_status_badge(model, "KNN Model"))
    st.caption(get_model_status_badge(scaler, "Scaler"))
    st.divider()

    st.markdown('<div class="section-header">Enter Patient Details</div>', unsafe_allow_html=True)
    raw_input = render_heart_input_form("knn")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict", key="knn_predict"):
        if model is None or scaler is None:
            st.error("❌ Model or scaler could not be loaded. Please verify files inside `models/`.")
            return
        try:
            input_df = encode_heart_input(raw_input)
            scaled_input = scaler.transform(input_df)
            prediction = model.predict(scaled_input)[0]
            probability = (
                model.predict_proba(scaled_input)[0][int(prediction)]
                if hasattr(model, "predict_proba")
                else None
            )
            display_heart_prediction_result(prediction, probability)
        except Exception as e:
            st.error(f"❌ Prediction failed. Please verify the model's expected input schema. Details: {e}")


# ==================================================================================
# NAIVE BAYES PAGE — HEART DISEASE
# ==================================================================================
def render_naive_bayes_page():
    st.markdown('<div class="gradient-title">Heart Disease Prediction using Naive Bayes</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">Classifies heart disease presence using a Gaussian Naive '
        'Bayes model on <code>heart.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    model = load_pickle_model(NAIVE_BAYES_PATH)
    scaler = load_pickle_model(SCALER_PATH)
    st.caption(get_model_status_badge(model, "Naive Bayes Model"))
    st.caption(get_model_status_badge(scaler, "Scaler"))
    st.divider()

    st.markdown('<div class="section-header">Enter Patient Details</div>', unsafe_allow_html=True)
    raw_input = render_heart_input_form("nb")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 Predict", key="nb_predict"):
        if model is None or scaler is None:
            st.error("❌ Model or scaler could not be loaded. Please verify files inside `models/`.")
            return
        try:
            input_df = encode_heart_input(raw_input)
            scaled_input = scaler.transform(input_df)
            prediction = model.predict(scaled_input)[0]
            probability = (
                model.predict_proba(scaled_input)[0][int(prediction)]
                if hasattr(model, "predict_proba")
                else None
            )
            display_heart_prediction_result(prediction, probability)
        except Exception as e:
            st.error(f"❌ Prediction failed. Please verify the model's expected input schema. Details: {e}")


# ==================================================================================
# MODEL COMPARISON PAGE
# ==================================================================================
def render_model_comparison_page():
    st.markdown('<div class="gradient-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">Benchmarking classification models on the heart-disease '
        'dataset using standard evaluation metrics.</div>',
        unsafe_allow_html=True,
    )

    # NOTE: These figures come from actually running train_model.py on the
    # provided heart.csv (stratified 80/20 split, random_state=42). Re-run
    # train_model.py and update these values if the dataset or split changes.
    comparison_data = {
        "Algorithm": ["Logistic Regression", "KNN", "Naive Bayes"],
        "Accuracy": [88.59, 88.59, 91.30],
        "Precision": [87.16, 88.57, 93.00],
        "Recall": [93.14, 91.18, 91.18],
        "F1 Score": [90.05, 89.86, 92.08],
    }
    comparison_df = pd.DataFrame(comparison_data)

    best_idx = comparison_df["Accuracy"].idxmax()
    best_algorithm = comparison_df.loc[best_idx, "Algorithm"]
    best_accuracy = comparison_df.loc[best_idx, "Accuracy"]

    st.markdown('<div class="section-header">Performance Metrics (%)</div>', unsafe_allow_html=True)

    def highlight_best_accuracy(row):
        """Highlights the row with the highest accuracy in the comparison table."""
        if row["Algorithm"] == best_algorithm:
            return ["background-color: #d9f2e6; color: #1b5e20; font-weight: 700;"] * len(row)
        return [""] * len(row)

    styled_df = comparison_df.style.apply(highlight_best_accuracy, axis=1).format(
        {"Accuracy": "{:.2f}%", "Precision": "{:.2f}%", "Recall": "{:.2f}%", "F1 Score": "{:.2f}%"}
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🏆 Best Algorithm", best_algorithm)
    with col2:
        st.metric("🎯 Best Accuracy", f"{best_accuracy:.2f}%")
    with col3:
        st.metric("📊 Models Compared", len(comparison_df))

    st.divider()
    st.markdown(f'<div class="section-header">Why {best_algorithm} Performs Best</div>', unsafe_allow_html=True)
    st.success(
        f"**Reason:** {best_algorithm} achieves the highest Accuracy ({best_accuracy:.2f}%) and the "
        "highest F1 Score among the three classifiers on this dataset. Gaussian Naive Bayes assumes "
        "features are conditionally independent given the class — a simplifying assumption that "
        "turns out to fit this heart-disease dataset well once features are standardized, letting "
        "it slightly outperform Logistic Regression's linear decision boundary and KNN's "
        "distance-based approach here. Results can shift with a different train/test split or "
        "random_state, so it's worth re-checking after any retraining."
    )


# ==================================================================================
# ABOUT PAGE
# ==================================================================================
def render_about_page():
    st.markdown('<div class="gradient-title">About This Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle-text">Academic details and project information.</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="info-card" style="text-align:left;">
                <p>👤 <b>Developer Name</b><br>Sarthak Appasaheb Thanekar</p>
                <p>🏫 <b>College</b><br>Zeal Polytechnic,Pune</p>
                <p>🧬 <b>Branch</b><br>Artificial Intelligence and Machine Learning</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card" style="text-align:left;">
                <p>📁 <b>Project Name</b><br>Machine Learning Algorithms Comparison</p>
                <p>🎓 <b>Year</b><br>Third Year Diploma</p>
                <p>🛠️ <b>Tech Stack</b><br>Streamlit · Pandas · NumPy · Joblib · Scikit-learn</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown(
        '<div class="footer-note">© Machine Learning Algorithms Comparison — '
        'Zeal Polytechnic, AIML Department</div>',
        unsafe_allow_html=True,
    )


# ==================================================================================
# MAIN APPLICATION ENTRY POINT
# ==================================================================================
def main():
    inject_custom_css()
    selected_page = render_sidebar()

    if selected_page == "🏠 Home":
        render_home_page()
    elif selected_page == "📈 Linear Regression":
        render_linear_regression_page()
    elif selected_page == "❤️ Logistic Regression":
        render_logistic_regression_page()
    elif selected_page == "🤖 KNN":
        render_knn_page()
    elif selected_page == "🧠 Naive Bayes":
        render_naive_bayes_page()
    elif selected_page == "📊 Model Comparison":
        render_model_comparison_page()
    elif selected_page == "ℹ️ About":
        render_about_page()


if __name__ == "__main__":
    main()