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

# Load expanded dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Expanded.csv")

print("Dataset shape:", df.shape)

# Separate features and target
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

# Split testing data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.125,
    random_state=42,
    stratify=y_temp
)

print("\nDATA SPLITTING RESULTS")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
print("Input features:", X_train.shape[1])

# ==========================================
# EXPANDED CATBOOST MODEL TRAINING
# ==========================================

print("\nTRAINING EXPANDED CATBOOST MODEL")

model = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.1,
    loss_function="MultiClass",
    eval_metric="TotalF1:average=Macro;use_weights=false",
    auto_class_weights="SqrtBalanced",
    random_seed=42,
    verbose=50,
    thread_count=-1
)

model.fit(
    X_train,
    y_train,
    cat_features=categorical_columns,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,
    use_best_model=True
)

# Validation predictions
y_pred = model.predict(X_val).ravel()

# Calculate performance
accuracy = accuracy_score(y_val, y_pred)

macro_f1 = f1_score(
    y_val, y_pred, average="macro"
)

balanced_acc = balanced_accuracy_score(
    y_val, y_pred
)

print("\nEXPANDED CATBOOST RESULTS")

print("Accuracy:",
      round(accuracy * 100, 2), "%")

print("Macro F1:",
      round(macro_f1 * 100, 2), "%")

print("Balanced Accuracy:",
      round(balanced_acc * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_val, y_pred))

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_val,
    y_pred,
    labels=["High", "Low", "Moderate"]
))

print("\nBest iteration:",
      model.get_best_iteration())

# Save trained model
model.save_model(
    str(Path(__file__).resolve().parents[1] / "models" / "stage3_expanded_catboost.cbm")
)

# Save performance results
results = pd.DataFrame([{
    "Model": "Expanded CatBoost",
    "Features": X_train.shape[1],
    "Accuracy": accuracy,
    "Macro_F1": macro_f1,
    "Balanced_Accuracy": balanced_acc
}])

results.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_expanded_catboost_results.csv"),
    index=False
)

print("\nMODEL SAVED SUCCESSFULLY")
print("EXPANDED CATBOOST TRAINING COMPLETED")


