import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from main import app, model, features, categorical_features

client = TestClient(app)

# Load corrected dataset
df = pd.read_csv("BRFSS_2022_Corrected.csv")

# Select 100 reproducible sample records
sample = df.sample(n=100, random_state=42)

# Apply original training preprocessing
X = sample[features].copy()

for col in categorical_features:
    X[col] = X[col].astype("string").fillna("Missing").astype(str)

# Direct model predictions
probabilities = model.predict_proba(X)

classes = np.array(model.classes_)

probabilities[:, classes == "Moderate"] *= 1.4

direct_predictions = classes[np.argmax(probabilities, axis=1)]

# Compare with FastAPI predictions
matches = 0
errors = 0

for i, (_, row) in enumerate(sample.iterrows()):

    payload = {
        col: None if pd.isna(row[col]) else float(row[col])
        for col in features
    }

    response = client.post("/predict", json=payload)

    if response.status_code == 200:
        api_prediction = response.json()["predicted_category"]

        if api_prediction == direct_predictions[i]:
            matches += 1
    else:
        errors += 1

print("\nMODEL CONSISTENCY CHECK")
print("-" * 40)
print("Total records tested:", len(sample))
print("Matching predictions:", matches)
print("Non-matching predictions:", len(sample) - matches - errors)
print("API errors:", errors)
print("Consistency:", matches / len(sample) * 100, "%")

if matches == len(sample):
    print("MODEL CONSISTENCY CHECK PASSED")
else:
    print("MODEL CONSISTENCY CHECK NEEDS REVIEW")