from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Load the dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Feature_Engineered.csv")

# Remove missing target values
data = df.dropna(subset=["Risk_Category"]).copy()

# Check target distribution
print("Total valid records:", len(data))

print("\nClass Distribution:")
print(data["Risk_Category"].value_counts())

print("\nClass Percentages:")
print(data["Risk_Category"].value_counts(
    normalize=True
).mul(100).round(2))

# Inspect feature columns
print("\nFEATURE DETAILS")

for col in data.columns:
    print(
        col,
        "| Unique values:", data[col].nunique(),
        "| Data type:", data[col].dtype,
        "| Missing:", data[col].isna().sum()
    )

# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# Check mental health day values
print("\nMENTAL HEALTH DAYS:")
print(data["MENTHLTH"].value_counts().sort_index())

# Verify target categories
print("\nTARGET CATEGORY VERIFICATION:")
print(pd.crosstab(
    data["MENTHLTH"],
    data["Risk_Category"]
))

# Check selected feature values
check_columns = [
    "GENHLTH",
    "PHYSHLTH",
    "SLEPTIM1",
    "ADDEPEV3",
    "EMPLOY1",
    "INCOME3",
    "DIABETE4",
    "DECIDE"
]

for col in check_columns:
    print("\nColumn:", col)
    print(data[col].value_counts().sort_index())

# Remove target-related and administrative columns
exclude_columns = [
    "Risk_Category", "MENTHLTH", "_MENT14D",
    "DECIDE",
    "_STATE", "FMONTH", "IDATE", "IMONTH",
    "IDAY", "IYEAR", "DISPCODE", "SEQNO",
    "_PSU", "QSTVER", "QSTLANG",
    "_STSTR", "_STRWT", "_RAWRAKE",
    "_WT2RAKE", "_LLCPWT2", "_LLCPWT",
    "SAFETIME", "CADULT1", "CTELNUM1",
    "CELLFON5", "CELLSEX1", "PVTRESD3",
    "CSTATE1", "LANDLINE", "_DUALUSE"
]

# Separate input and target
X = data.drop(
    columns=exclude_columns,
    errors="ignore"
).copy()

y = data["Risk_Category"].copy()

# Clean selected special response codes
for col in ["GENHLTH", "ADDEPEV3", "DIABETE4", "EXERANY2"]:
    X[col] = X[col].replace({
        7: np.nan,
        9: np.nan
    })

X["PHYSHLTH"] = X["PHYSHLTH"].replace({
    77: np.nan,
    88: 0,
    99: np.nan
})

X["SLEPTIM1"] = X["SLEPTIM1"].replace({
    77: np.nan,
    99: np.nan
})

X["INCOME3"] = X["INCOME3"].replace({
    77: np.nan,
    99: np.nan
})

X["EMPLOY1"] = X["EMPLOY1"].replace({
    9: np.nan
})

# Inspect prepared features
print("\nFEATURE PREPARATION COMPLETED")
print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Missing values:", X.isna().sum().sum())

# Identify numerical measurement columns
numerical_columns = [
    "HHADULT", "PHYSHLTH", "SLEPTIM1",
    "CHILDREN", "WEIGHT2", "HEIGHT3",
    "_AGE80", "HTIN4", "HTM4",
    "WTKG3", "_BMI5", "DROCDY4_",
    "_DRNKWK2"
]

# Identify categorical features
categorical_columns = [
    col for col in X.columns
    if col not in numerical_columns
]

# Prepare categorical values
for col in categorical_columns:
    X[col] = X[col].astype(
        "string"
    ).fillna("Missing").astype(str)

# Separate testing data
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

print("\nDATA PREPARATION COMPLETED")

print("Categorical features:", len(categorical_columns))
print("Numerical features:", len(numerical_columns))
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb

# Prepare categorical features
X_train_lgb = X_train.copy()
X_val_lgb = X_val.copy()

for col in categorical_columns:

    X_train_lgb[col] = X_train_lgb[col].astype(
        "category"
    )

    X_val_lgb[col] = pd.Categorical(
        X_val_lgb[col],
        categories=X_train_lgb[col].cat.categories
    )

# Encode target labels
encoder = LabelEncoder()

y_train_encoded = encoder.fit_transform(y_train)
y_val_encoded = encoder.transform(y_val)

# Calculate class weights
weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train_encoded
)

weights = np.sqrt(weights)

print("\nTRAINING LIGHTGBM MODEL...")

# Create LightGBM model
lgb_model = LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    num_leaves=31,
    random_state=42,
    n_jobs=4,
    verbosity=-1
)

# Train the model
lgb_model.fit(
    X_train_lgb,
    y_train_encoded,
    sample_weight=weights,
    categorical_feature=categorical_columns,
    eval_set=[
        (X_val_lgb, y_val_encoded)
    ],
    eval_metric="multi_logloss",
    callbacks=[
        lgb.log_evaluation(50)
    ]
)

# Predict validation data
predictions = lgb_model.predict(X_val_lgb)

# Convert predictions into original labels
y_pred_lgb = encoder.inverse_transform(predictions)

# Calculate evaluation metrics
accuracy = accuracy_score(y_val, y_pred_lgb)

macro_f1 = f1_score(
    y_val,
    y_pred_lgb,
    average="macro"
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    y_pred_lgb
)

# Display results
print("\nLIGHTGBM VALIDATION RESULTS")

print("Accuracy:", accuracy)
print("Macro F1 Score:", macro_f1)
print("Balanced Accuracy:", balanced_accuracy)

print("\nClassification Report:")
print(classification_report(y_val, y_pred_lgb))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred_lgb))

# Save trained model
lgb_model.booster_.save_model(
    str(Path(__file__).resolve().parents[1] / "models" / "stage3_lightgbm_experiment.txt")
)

# Save evaluation results
results = pd.DataFrame({
    "Model": ["LightGBM"],
    "Accuracy": [accuracy],
    "Macro F1": [macro_f1],
    "Balanced Accuracy": [balanced_accuracy]
})

results.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_lightgbm_results.csv"),
    index=False
)

print("\nLightGBM model saved successfully!")
print("LightGBM results saved successfully!")

