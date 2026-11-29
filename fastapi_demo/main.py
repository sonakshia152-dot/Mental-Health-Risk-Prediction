
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from catboost import CatBoostClassifier
from pathlib import Path

import pandas as pd
import numpy as np


# Initialize FastAPI
app = FastAPI(
    title="AI Mental Wellness Analyzer",
    version="2.0"
)

BASE_DIR = Path(__file__).resolve().parent


# Load final trained model
model = CatBoostClassifier()

model.load_model(
    str(BASE_DIR / "stage3_corrected_catboost.cbm")
)

features = model.feature_names_


# Numerical features
numerical_features = [
    "PHYSHLTH",
    "SLEPTIM1",
    "_BMI5",
    "_AGE80",
    "CHILDREN"
]

# Categorical features
categorical_features = [
    col for col in features
    if col not in numerical_features
]


# Input validation
class WellnessInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    PHYSHLTH: int | None = Field(None, ge=0, le=30)
    SLEPTIM1: int | None = Field(None, ge=1, le=24)

    BMI5: float | None = Field(
        None, alias="_BMI5", gt=0, le=100
    )

    AGE80: int | None = Field(
        None, alias="_AGE80", ge=18, le=80
    )

    CHILDREN: int | None = Field(None, ge=0, le=87)

    GENHLTH: int | None = Field(None, ge=1, le=5)
    ADDEPEV3: int | None = Field(None, ge=1, le=2)
    EXERANY2: int | None = Field(None, ge=1, le=2)
    EMPLOY1: int | None = Field(None, ge=1, le=8)
    INCOME3: int | None = Field(None, ge=1, le=11)
    MARITAL: int | None = Field(None, ge=1, le=6)
    EDUCA: int | None = Field(None, ge=1, le=6)
    MEDCOST1: int | None = Field(None, ge=1, le=2)
    DIFFALON: int | None = Field(None, ge=1, le=2)
    SMOKE100: int | None = Field(None, ge=1, le=2)
    DIABETE4: int | None = Field(None, ge=1, le=4)
    ASTHMA3: int | None = Field(None, ge=1, le=2)
    CVDINFR4: int | None = Field(None, ge=1, le=2)
    CVDCRHD4: int | None = Field(None, ge=1, le=2)
    CVDSTRK3: int | None = Field(None, ge=1, le=2)
    CHCCOPD3: int | None = Field(None, ge=1, le=2)
    CHCKDNY2: int | None = Field(None, ge=1, le=2)
    HAVARTH4: int | None = Field(None, ge=1, le=2)
    CHCSCNC1: int | None = Field(None, ge=1, le=2)
    CHCOCNC1: int | None = Field(None, ge=1, le=2)
    DEAF: int | None = Field(None, ge=1, le=2)
    BLIND: int | None = Field(None, ge=1, le=2)
    DIFFWALK: int | None = Field(None, ge=1, le=2)
    DIFFDRES: int | None = Field(None, ge=1, le=2)
    VETERAN3: int | None = Field(None, ge=1, le=2)
    RENTHOM1: int | None = Field(None, ge=1, le=3)


# Homepage
@app.get("/")
def home():

    return FileResponse(
        BASE_DIR / "static" / "index.html"
    )


# API health check
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "Threshold Optimized CatBoost",
        "input_features": len(features)
    }


# Model information
@app.get("/model-info")
def model_info():

    return {
        "model": "Threshold Optimized CatBoost",
        "dataset": "BRFSS 2022",
        "features": len(features),
        "test_records": 87213,
        "test_accuracy": 78.39,
        "macro_f1": 53.75,
        "balanced_accuracy": 53.97,
        "moderate_multiplier": 1.4,
        "categories": ["Low", "Moderate", "High"]
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: WellnessInput):

    # Convert input into dictionary
    values = data.model_dump(by_alias=True)

    # Prepare numerical and categorical features
    for col in numerical_features:

        if values[col] is None:
            values[col] = np.nan

    for col in categorical_features:

        if values[col] is None:
            values[col] = "Missing"

        else:
            values[col] = str(float(values[col]))

    # Arrange features in original training order
    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    # Generate prediction probabilities
    probabilities = model.predict_proba(input_data)

    classes = np.array(model.classes_)

    # Apply final threshold optimization
    adjusted_scores = probabilities.copy()

    adjusted_scores[:, classes == "Moderate"] *= 1.4

    # Select predicted category
    prediction = classes[
        np.argmax(adjusted_scores[0])
    ]

    return {
        "predicted_category": str(prediction),
        "model": "Threshold Optimized CatBoost",
        "notice": (
            "Educational prototype only. "
            "Not a clinical diagnosis. "
            "Trained on US survey data and not "
            "validated for the Indian population."
        )
    }
# Bulk assessment input
class BatchInput(BaseModel):
    records: list[WellnessInput] = Field(
        min_length=1,
        max_length=1000
    )


# Batch prediction endpoint
@app.post("/predict-batch")
def predict_batch(data: BatchInput):

    all_records = []

    # Prepare each person's data
    for record in data.records:

        values = record.model_dump(by_alias=True)

        for col in numerical_features:
            if values[col] is None:
                values[col] = np.nan

        for col in categorical_features:
            if values[col] is None:
                values[col] = "Missing"
            else:
                values[col] = str(float(values[col]))

        all_records.append(values)

    # Convert all records into a DataFrame
    input_data = pd.DataFrame(
        all_records,
        columns=features
    )

    # Predict all records together
    probabilities = model.predict_proba(input_data)

    classes = np.array(model.classes_)

    # Apply threshold optimization
    adjusted_scores = probabilities.copy()
    adjusted_scores[:, classes == "Moderate"] *= 1.4

    predictions = classes[
        np.argmax(adjusted_scores, axis=1)
    ]

    results = []

    summary = {
        "Low": 0,
        "Moderate": 0,
        "High": 0
    }

    # Generate individual results
    for i, prediction in enumerate(predictions):

        category = str(prediction)

        results.append({
            "person_id": i + 1,
            "predicted_category": category
        })

        summary[category] += 1

    return {
        "total_records": len(results),
        "model": "Threshold Optimized CatBoost",
        "summary": summary,
        "results": results,
        "notice": (
            "Educational prototype only. "
            "Not a clinical diagnosis. "
            "Not validated for the Indian population."
        )
    }