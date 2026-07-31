import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_absolute_error, mean_squared_error,
)

# ==================================================================================
# PATH CONSTANTS
# ==================================================================================
HEART_CSV_PATH = "heart.csv"
INSURANCE_CSV_PATH = "insurance.csv"

MODELS_DIR = "models"
LINEAR_REGRESSION_PATH = os.path.join(MODELS_DIR, "linear_regression.pkl")
LOGISTIC_REGRESSION_PATH = os.path.join(MODELS_DIR, "logistic_regression.pkl")
KNN_MODEL_PATH = os.path.join(MODELS_DIR, "knn_model.pkl")
NAIVE_BAYES_PATH = os.path.join(MODELS_DIR, "naive_bayes.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Final feature order expected AFTER one-hot encoding heart.csv.
# Must match app.py's ENCODED_HEART_COLUMNS exactly.
ENCODED_HEART_COLUMNS = [
    "Age", "Sex_M",
    "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA",
    "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG_Normal", "RestingECG_ST",
    "MaxHR", "ExerciseAngina_Y", "Oldpeak",
    "ST_Slope_Flat", "ST_Slope_Up",
]

# Final feature order expected AFTER one-hot encoding insurance.csv.
# Must match app.py's ENCODED_INSURANCE_COLUMNS exactly.
ENCODED_INSURANCE_COLUMNS = [
    "age", "sex_male", "bmi", "children", "smoker_yes",
    "region_northwest", "region_southeast", "region_southwest",
]

HEART_CATEGORICAL_COLUMNS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
INSURANCE_CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]


# ==================================================================================
# UTILITY FUNCTIONS
# ==================================================================================
def ensure_models_dir():
    """Creates the /models directory if it does not already exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)


def load_dataset(path: str) -> pd.DataFrame:
    """
    Loads a CSV dataset from disk with clear error handling.

    Args:
        path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please place it in the project root."
        )
    return pd.read_csv(path)


def one_hot_encode(df: pd.DataFrame, categorical_columns: list, expected_columns: list) -> pd.DataFrame:
    """
    One-hot encodes categorical columns (drop_first=True) and reindexes the
    result to match an exact expected column order — guaranteeing the encoded
    dataframe always has the same shape/order regardless of category presence
    in a given data split.

    Args:
        df (pd.DataFrame): Input dataframe (features only, no target column).
        categorical_columns (list): Names of categorical columns to encode.
        expected_columns (list): Exact final column order to enforce.

    Returns:
        pd.DataFrame: Encoded dataframe matching expected_columns exactly.
    """
    encoded_df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
    # Reindex guarantees identical column set/order every run, filling any
    # missing dummy column (e.g. a category absent from this split) with 0.
    encoded_df = encoded_df.reindex(columns=expected_columns, fill_value=0)
    return encoded_df.astype(float)


def print_classification_metrics(model_name: str, y_true, y_pred):
    """Prints Accuracy, Precision, Recall, and F1 Score for a classifier."""
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, zero_division=0) * 100
    recall = recall_score(y_true, y_pred, zero_division=0) * 100
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100

    print(f"\n--- {model_name} ---")
    print(f"Accuracy  : {accuracy:.2f}%")
    print(f"Precision : {precision:.2f}%")
    print(f"Recall    : {recall:.2f}%")
    print(f"F1 Score  : {f1:.2f}%")


# ==================================================================================
# TRAIN: LINEAR REGRESSION — INSURANCE COST PREDICTION
# ==================================================================================
def train_linear_regression():
    """Trains and saves the Linear Regression model for insurance cost prediction."""
    print("\n" + "=" * 70)
    print("Training Linear Regression (Insurance Cost Prediction)")
    print("=" * 70)

    df = load_dataset(INSURANCE_CSV_PATH)

    # Basic cleanup
    df = df.dropna().drop_duplicates()

    target_column = "charges"
    X_raw = df.drop(columns=[target_column])
    y = df[target_column]

    X_encoded = one_hot_encode(X_raw, INSURANCE_CATEGORICAL_COLUMNS, ENCODED_INSURANCE_COLUMNS)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # NOTE: Linear Regression uses UNSCALED encoded features (matches app.py)
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\n--- Linear Regression ---")
    print(f"R2 Score : {r2:.4f}")
    print(f"MAE      : {mae:,.2f}")
    print(f"RMSE     : {rmse:,.2f}")

    joblib.dump(model, LINEAR_REGRESSION_PATH)
    print(f"\n✅ Saved model to: {LINEAR_REGRESSION_PATH}")


# ==================================================================================
# TRAIN: HEART DISEASE MODELS (Logistic Regression, KNN, Naive Bayes) + SCALER
# ==================================================================================
def train_heart_disease_models():
    """Trains and saves Logistic Regression, KNN, Naive Bayes, and the shared scaler."""
    print("\n" + "=" * 70)
    print("Training Heart Disease Models (Logistic Regression, KNN, Naive Bayes)")
    print("=" * 70)

    df = load_dataset(HEART_CSV_PATH)
    df = df.dropna().drop_duplicates()

    target_column = "HeartDisease"
    X_raw = df.drop(columns=[target_column])
    y = df[target_column]

    X_encoded = one_hot_encode(X_raw, HEART_CATEGORICAL_COLUMNS, ENCODED_HEART_COLUMNS)

    # Stratified split preserves the class balance of HeartDisease in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Shared StandardScaler — fit ONLY on training data, reused for all 3 models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------- Logistic Regression ----------------
    logistic_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    logistic_model.fit(X_train_scaled, y_train)
    logistic_preds = logistic_model.predict(X_test_scaled)
    print_classification_metrics("Logistic Regression", y_test, logistic_preds)

    # ---------------- K-Nearest Neighbors ----------------
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)
    knn_preds = knn_model.predict(X_test_scaled)
    print_classification_metrics("KNN", y_test, knn_preds)

    # ---------------- Gaussian Naive Bayes ----------------
    naive_bayes_model = GaussianNB()
    naive_bayes_model.fit(X_train_scaled, y_train)
    nb_preds = naive_bayes_model.predict(X_test_scaled)
    print_classification_metrics("Naive Bayes", y_test, nb_preds)

    # ---------------- Save all artifacts ----------------
    joblib.dump(logistic_model, LOGISTIC_REGRESSION_PATH)
    joblib.dump(knn_model, KNN_MODEL_PATH)
    joblib.dump(naive_bayes_model, NAIVE_BAYES_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\n✅ Saved model to: {LOGISTIC_REGRESSION_PATH}")
    print(f"✅ Saved model to: {KNN_MODEL_PATH}")
    print(f"✅ Saved model to: {NAIVE_BAYES_PATH}")
    print(f"✅ Saved scaler to: {SCALER_PATH}")


# ==================================================================================
# MAIN ENTRY POINT
# ==================================================================================
def main():
    ensure_models_dir()

    try:
        train_linear_regression()
    except FileNotFoundError as e:
        print(f"\n⚠️ Skipped Linear Regression training: {e}")
    except Exception as e:
        print(f"\n❌ Linear Regression training failed: {e}")

    try:
        train_heart_disease_models()
    except FileNotFoundError as e:
        print(f"\n⚠️ Skipped heart disease model training: {e}")
    except Exception as e:
        print(f"\n❌ Heart disease model training failed: {e}")

    print("\n" + "=" * 70)
    print("Training complete. Check the /models directory for saved .pkl files.")
    print("=" * 70)


if __name__ == "__main__":
    main()