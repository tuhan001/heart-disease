from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from app.schemas import HeartDiseaseInput

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Machine Learning API using FastAPI",
    version="1.0.0"
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "heart_model.joblib"

if not MODEL_PATH.is_file():
    raise RuntimeError(f"Model file not found: {MODEL_PATH}")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]
model_type = saved_data["model_type"]


@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/info")
def info():
    return {
        "model_type": model_type,
        "features": features,
        "total_features": len(features)
    }


@app.post("/predict")
def predict(data: HeartDiseaseInput):
    input_data = pd.DataFrame(
        [data.model_dump()],
        columns=features
    )

    prediction = int(model.predict(input_data)[0])
    probability = model.predict_proba(input_data)[0][1]

    return {
        "heart_disease": bool(prediction),
        "prediction": prediction,
        "probability": round(float(probability), 4)
    }