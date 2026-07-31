# ❤️ Heart Disease ML Project

A Streamlit-powered machine learning web app that predicts **heart disease risk** and **insurance costs**, built to compare four core ML algorithms — Linear Regression, Logistic Regression, K-Nearest Neighbors, and Gaussian Naive Bayes — on real-world datasets.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📌 Overview

This project trains and deploys four supervised learning models through a single, polished Streamlit dashboard:

| Algorithm | Task | Dataset |
|---|---|---|
| 📈 Linear Regression | Predict medical insurance charges | `insurance.csv` |
| ❤️ Logistic Regression | Classify heart disease presence | `heart.csv` |
| 🤖 K-Nearest Neighbors (KNN) | Classify heart disease presence | `heart.csv` |
| 🧠 Gaussian Naive Bayes | Classify heart disease presence | `heart.csv` |

Each model is trained offline (`train_model.py`) and served through a live prediction interface (`app.py`), with a dedicated page comparing classifier performance on Accuracy, Precision, Recall, and F1 Score.

---

## 🎯 Model Performance

| Algorithm | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 88.59% | 87.16% | 93.14% | 90.05% |
| KNN | 88.59% | 88.57% | 91.18% | 89.86% |
| **Naive Bayes** 🏆 | **91.30%** | 93.00% | 91.18% | 92.08% |

*(Computed on an 80/20 stratified split, `random_state=42`. Re-run `train_model.py` to reproduce.)*

---

## ✨ Features

- 🎨 Modern, custom-styled Streamlit UI with gradient headers, hover cards, and color-coded results
- ⚡ Instant predictions via pre-trained models loaded with `joblib`
- 🧮 Consistent one-hot encoding pipeline shared between training and inference
- 📊 Live model comparison dashboard with the best-performing algorithm highlighted
- 🛡️ Input validation and exception handling around every model load and prediction

---

## 🗂️ Project Structure

```
Heart_Disease_ML_Project/
│
├── app.py                  # Streamlit frontend
├── train_model.py          # Model training & evaluation script
├── requirements.txt        # Python dependencies
├── README.md
├── heart.csv                # Heart disease dataset
├── insurance.csv            # Insurance cost dataset
├── heart_model.pkl                # Heart disease hear_model.pkl file
├── columns.pkl            # Heart disease columns.pkl file
│
├── models/
│   ├── linear_regression.pkl
│   ├── logistic_regression.pkl
│   ├── knn_model.pkl
│   ├── naive_bayes.pkl
│   └── scaler.pkl
│
└── assets/
```

---

## ⚙️ Tech Stack

- **Frontend:** Streamlit
- **ML:** scikit-learn
- **Data:** Pandas, NumPy
- **Model Persistence:** Joblib

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/Heart_Disease_ML_Project.git
cd Heart_Disease_ML_Project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the models
```bash
python train_model.py
```
This generates all `.pkl` files inside `models/`.

### 4. Launch the app
```bash
streamlit run app.py
```

---

## 📊 Datasets

- **Heart Disease Dataset** — 918 records, 11 clinical features (Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope), binary target `HeartDisease`.
- **Insurance Dataset** — 1,338 records with age, sex, BMI, children, smoker status, and region, target `charges`.

---

## 🧑‍💻 Author

**Sarthak Appasaheb Thanker**
Zeal Polytechnic.Pune — Artificial Intelligence and Machine Learning
Third Year Diploma

---

## 📄 License

This project is open-sourced for academic and educational purposes under the MIT License.
