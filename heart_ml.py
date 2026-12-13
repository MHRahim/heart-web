from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FILES = [
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.switzerland.data",
    "processed.va.data",
]
COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    frames = []
    for name in DATA_FILES:
        path = DATA_DIR / name
        df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
        df["source"] = name
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    for col in COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    # Known impossible zeros in these datasets; treat as missing.
    for col in ["trestbps", "chol"]:
        data.loc[data[col] == 0, col] = np.nan
    data["target"] = (data["target"] > 0).astype(int)
    return data


def build_preprocessor(scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ]
    )


def get_models():
    return {
        "Random Forest": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", RandomForestClassifier(n_estimators=300, random_state=42)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=11)),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", GaussianNB()),
            ]
        ),
    }


def train_and_evaluate(test_size=0.2, random_state=42):
    data = load_data()
    X = data[FEATURES].copy()
    y = data["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = get_models()
    metrics = []
    trained = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, preds),
                "Precision": precision_score(y_test, preds, zero_division=0),
                "Recall": recall_score(y_test, preds, zero_division=0),
                "F1": f1_score(y_test, preds, zero_division=0),
            }
        )
        trained[name] = pipeline

    metrics_df = pd.DataFrame(metrics).set_index("Model")
    return {
        "data": data,
        "models": trained,
        "metrics": metrics_df,
        "X_test": X_test,
        "y_test": y_test,
    }


def predict_single(models, input_data):
    row = pd.DataFrame([input_data], columns=FEATURES)
    results = []
    for name, pipeline in models.items():
        pred = int(pipeline.predict(row)[0])
        prob = None
        if hasattr(pipeline, "predict_proba"):
            prob = float(pipeline.predict_proba(row)[0][1])
        results.append({"Model": name, "Prediction": pred, "Disease Probability": prob})
    return pd.DataFrame(results)
