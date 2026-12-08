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

# Handle categorical missing values
for col in categorical_columns:
    X[col] = (
        X[col]
        .astype("string")
        .fillna("Missing")
        .astype(str)
    )

# Recreate original data split
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Testing records:", len(X_test))

# Load selected trained model
model = CatBoostClassifier()

model.load_model(
    str(Path(__file__).resolve().parents[1] / "models" / "stage3_corrected_catboost.cbm")
)

# Generate prediction probabilities
probabilities = model.predict_proba(X_test)

classes = np.array(model.classes_)

# Apply selected threshold configuration
adjusted_scores = probabilities.copy()

adjusted_scores[:, classes == "Moderate"] *= 1.4
adjusted_scores[:, classes == "High"] *= 1.0
adjusted_scores[:, classes == "Low"] *= 1.0

# Final predictions
y_pred = classes[
    np.argmax(adjusted_scores, axis=1)
]

# Calculate final performance
accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

balanced_acc = balanced_accuracy_score(
    y_test, y_pred
)

print("\nFINAL TEST SET RESULTS")

print("Accuracy:",
      round(accuracy * 100, 2), "%")

print("Macro F1:",
      round(macro_f1 * 100, 2), "%")

print("Balanced Accuracy:",
      round(balanced_acc * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX")

labels = ["High", "Low", "Moderate"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print(cm)

# Save final evaluation results
results = pd.DataFrame([{
    "Model": "Threshold Optimized CatBoost",
    "Features": X.shape[1],
    "Test_Records": len(X_test),
    "Moderate_Weight": 1.4,
    "High_Weight": 1.0,
    "Accuracy": accuracy,
    "Macro_F1": macro_f1,
    "Balanced_Accuracy": balanced_acc
}])

results.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_final_test_results.csv"),
    index=False
)

# Save confusion matrix
pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_final_confusion_matrix.csv"))

# Save classification report
report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_final_classification_report.csv")
)

print("\nFINAL RESULTS SAVED SUCCESSFULLY")
print("FINAL MODEL EVALUATION COMPLETED")


