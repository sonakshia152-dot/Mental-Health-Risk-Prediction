from pathlib import Path
import pandas as pd
import numpy as np

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Load corrected dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Corrected.csv")

X = df.drop(columns=["Risk_Category"])
y = df["Risk_Category"]

# Identify numerical and categorical features
numerical_columns = [
    "PHYSHLTH",
    "SLEPTIM1",
    "_BMI5",
    "_AGE80",
    "CHILDREN"
]

categorical_columns = [
    col for col in X.columns
    if col not in numerical_columns
]

# Prepare categorical features
for col in categorical_columns:
    X[col] = (
        X[col]
        .astype("string")
        .fillna("Missing")
        .astype(str)
    )

# Recreate the same data split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.125,
    random_state=42,
    stratify=y_temp
)

# Binary targets for classifier 1
# Low vs Moderate and High
y_train_1 = (y_train != "Low").astype(int)
y_val_1 = (y_val != "Low").astype(int)

# Binary targets for classifier 2
# Low and Moderate vs High
y_train_2 = (y_train == "High").astype(int)
y_val_2 = (y_val == "High").astype(int)

# Common model parameters
parameters = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.1,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "random_seed": 42,
    "verbose": 50,
    "thread_count": -1
}

# Train classifier 1
print("\nTRAINING CLASSIFIER 1")
print("Low vs Moderate/High")

model_1 = CatBoostClassifier(**parameters)

model_1.fit(
    X_train,
    y_train_1,
    cat_features=categorical_columns,
    eval_set=(X_val, y_val_1),
    early_stopping_rounds=30
)

# Train classifier 2
print("\nTRAINING CLASSIFIER 2")
print("Low/Moderate vs High")

model_2 = CatBoostClassifier(**parameters)

model_2.fit(
    X_train,
    y_train_2,
    cat_features=categorical_columns,
    eval_set=(X_val, y_val_2),
    early_stopping_rounds=30
)

# Generate cumulative probabilities
p_above_low = model_1.predict_proba(X_val)[:, 1]
p_high = model_2.predict_proba(X_val)[:, 1]

# Correct inconsistent probability ordering
inconsistent = p_high > p_above_low

midpoint = (
    p_high[inconsistent] +
    p_above_low[inconsistent]
) / 2

p_high[inconsistent] = midpoint
p_above_low[inconsistent] = midpoint

# Calculate probabilities for three categories
p_low = 1 - p_above_low
p_moderate = p_above_low - p_high

probabilities = np.column_stack([
    p_low,
    p_moderate,
    p_high
])

classes = np.array([
    "Low",
    "Moderate",
    "High"
])

# Optimize decision multipliers on validation data
results = []
best_f1 = -1
best_predictions = None

for moderate_weight in np.arange(1.0, 3.1, 0.1):

    for high_weight in np.arange(0.8, 2.1, 0.1):

        adjusted = probabilities.copy()

        adjusted[:, 1] *= moderate_weight
        adjusted[:, 2] *= high_weight

        predictions = classes[
            np.argmax(adjusted, axis=1)
        ]

        accuracy = accuracy_score(
            y_val, predictions
        )

        macro_f1 = f1_score(
            y_val, predictions,
            average="macro"
        )

        balanced_acc = balanced_accuracy_score(
            y_val, predictions
        )

        results.append({
            "Moderate_Weight": moderate_weight,
            "High_Weight": high_weight,
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Balanced_Accuracy": balanced_acc
        })

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_predictions = predictions.copy()

# Compare configurations
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro_F1",
    ascending=False
).reset_index(drop=True)

print("\nBEST ORDINAL CLASSIFICATION RESULTS")
print(results_df.iloc[0])

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_val, best_predictions
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_val,
    best_predictions,
    labels=["High", "Low", "Moderate"]
))

# Save trained models
model_1.save_model(str(Path(__file__).resolve().parents[1] / "models" / "stage3_ordinal_model_1.cbm"))
model_2.save_model(str(Path(__file__).resolve().parents[1] / "models" / "stage3_ordinal_model_2.cbm"))

# Save results
results_df.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_ordinal_results.csv"),
    index=False
)

print("\nORDINAL CLASSIFICATION COMPLETED")


