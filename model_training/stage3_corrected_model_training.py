from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# Load corrected dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Corrected.csv")

print("Dataset shape:", df.shape)

# Separate input features and target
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

# Prepare categorical missing values for CatBoost
for col in categorical_columns:
    X[col] = (
        X[col]
        .astype("string")
        .fillna("Missing")
        .astype(str)
    )

# Separate 20% test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Separate training and validation data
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

print("\nNumerical features:",
      len(numerical_columns))

print("Categorical features:",
      len(categorical_columns))

print("\nTRAINING CLASS DISTRIBUTION")
print(y_train.value_counts())

print("\nVALIDATION CLASS DISTRIBUTION")
print(y_val.value_counts())

print("\nTESTING CLASS DISTRIBUTION")
print(y_test.value_counts())

print("\nDATA PREPARATION COMPLETED")
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nTRAINING CORRECTED CATBOOST MODEL")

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

# Train model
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
macro_f1 = f1_score(y_val, y_pred, average="macro")
balanced_acc = balanced_accuracy_score(y_val, y_pred)

print("\nCORRECTED CATBOOST RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1 * 100, 2), "%")
print("Balanced Accuracy:", round(balanced_acc * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_val, y_pred))

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_val, y_pred,
    labels=["High", "Low", "Moderate"]
))

print("\nBest iteration:", model.get_best_iteration())

# Save model
model.save_model(str(Path(__file__).resolve().parents[1] / "models" / "stage3_corrected_catboost.cbm"))

# Save results
results = pd.DataFrame([{
    "Model": "Corrected CatBoost",
    "Features": X_train.shape[1],
    "Accuracy": accuracy,
    "Macro_F1": macro_f1,
    "Balanced_Accuracy": balanced_acc
}])

results.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_corrected_catboost_results.csv"),
    index=False
)

print("\nMODEL SAVED SUCCESSFULLY")
print("CORRECTED CATBOOST TRAINING COMPLETED")


