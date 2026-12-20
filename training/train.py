

import os
import joblib
import argparse
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

def train_model(csv_path):
    df = pd.read_csv(csv_path)

    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = df[FEATURES]
    y = df["target"]

    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions))

    os.makedirs("model", exist_ok=True)

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "model_type": "RandomForestClassifier",
        "target_classes": [0, 1]
    }, "model/heart_model.joblib")

    print("Model saved successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/heart.csv",
        help="Path to the downloaded dataset CSV"
    )
    args = parser.parse_args()

    train_model(args.csv)