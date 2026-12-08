from pathlib import Path
import pandas as pd
import numpy as np

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
    classification_report,
    confusion_matrix
)

# Load corrected dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Corrected.csv")

X = df.drop(columns=["Risk_Category"])
y = df["Risk_Category"]

# Numerical features
numerical_columns = [
    "PHYSHLTH",
    "SLEPTIM1",
    "_BMI5",
    "_AGE80",
    "CHILDREN"
]

# Categorical features
categorical_columns = [
    col for col in X.columns
    if col not in numerical_columns
]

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

# Load trained model
model = CatBoostClassifier()
model.load_model(str(Path(__file__).resolve().parents[1] / "models" / "stage3_corrected_catboost.cbm"))

print("Model loaded successfully")

# Predict class probabilities
probabilities = model.predict_proba(X_val)

classes = np.array(model.classes_)

print("Model classes:", classes)

moderate_index = np.where(classes == "Moderate")[0][0]
high_index = np.where(classes == "High")[0][0]

results = []

best_f1 = -1
best_predictions = None

# Experiment with different decision multipliers
for moderate_weight in np.arange(1.0, 3.1, 0.1):

    for high_weight in np.arange(0.8, 1.6, 0.1):

        adjusted = probabilities.copy()

        adjusted[:, moderate_index] *= moderate_weight
        adjusted[:, high_index] *= high_weight

        predictions = classes[
            np.argmax(adjusted, axis=1)
        ]

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val, predictions, average="macro"
        )

        balanced_acc = balanced_accuracy_score(
            y_val, predictions
        )

        moderate_recall = recall_score(
            y_val,
            predictions,
            labels=["Moderate"],
            average=None
        )[0]

        results.append({
            "Moderate_Weight": round(moderate_weight, 2),
            "High_Weight": round(high_weight, 2),
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Balanced_Accuracy": balanced_acc,
            "Moderate_Recall": moderate_recall
        })

        if macro_f1 > best_f1:

            best_f1 = macro_f1
            best_predictions = predictions.copy()

# Create comparison report
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro_F1",
    ascending=False
).reset_index(drop=True)

print("\nTOTAL EXPERIMENTS:", len(results_df))

print("\nTOP 10 CONFIGURATIONS")
print(results_df.head(10).to_string(index=False))

print("\nBEST CONFIGURATION")
print(results_df.iloc[0])

print("\nOPTIMIZED CLASSIFICATION REPORT")
print(classification_report(
    y_val, best_predictions
))

print("\nOPTIMIZED CONFUSION MATRIX")
print(confusion_matrix(
    y_val,
    best_predictions,
    labels=["High", "Low", "Moderate"]
))

# Save all experiment results
results_df.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_threshold_optimization_results.csv"),
    index=False
)

# Save best configuration
results_df.head(1).to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_best_threshold_configuration.csv"),
    index=False
)

print("\nTHRESHOLD OPTIMIZATION COMPLETED")


