from pathlib import Path
import pandas as pd

# Load the complete feature-engineered dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Feature_Engineered.csv")

# Check dataset size
print("Dataset Shape:", df.shape)

# Check available columns
print("\nTotal Columns:", len(df.columns))

# Check target categories
print("\nRisk Categories:")
print(df["Risk_Category"].value_counts(dropna=False))

# Check important target-related columns
print("\nTarget-related Columns:")
for col in ["MENTHLTH", "Risk_Category", "_MENT14D"]:
    print(col, ":", col in df.columns)
    # Step 3: Check all available feature columns

print("\nALL DATASET COLUMNS:")
for i, col in enumerate(df.columns, start=1):
    print(i, col)

# Remove rows where the target category is missing
data = df.dropna(subset=["Risk_Category"]).copy()

print("\nRecords available for training:", len(data))
# Step 4: Prepare input features

# Columns that should not be used for prediction
exclude_columns = [
    "Risk_Category",
    "MENTHLTH",
    "_MENT14D",
    "DECIDE",

    # Survey identification and administrative columns
    "_STATE", "FMONTH", "IDATE", "IMONTH",
    "IDAY", "IYEAR", "DISPCODE", "SEQNO",
    "_PSU", "QSTVER", "QSTLANG",

    # Survey sampling and weighting columns
    "_STSTR", "_STRWT", "_RAWRAKE",
    "_WT2RAKE", "_LLCPWT2", "_LLCPWT"
]

# Select remaining columns
features = [
    col for col in data.columns
    if col not in exclude_columns
]

# Separate input and output
X = data[features].copy()
y = data["Risk_Category"]

# Convert inputs to numeric values
X = X.apply(pd.to_numeric, errors="coerce")

print("\nTotal input features:", len(features))
print("Input data shape:", X.shape)
print("Target data shape:", y.shape)
print("\nMissing input values:", X.isna().sum().sum())
# Step 7: Clean special BRFSS response codes

import numpy as np

# Columns where 7 and 9 mean unknown/refused
for col in ["GENHLTH", "EXERANY2", "ADDEPEV3", "DIABETE4"]:
    X[col] = X[col].replace({7: np.nan, 9: np.nan})

# Physical health: 88 means zero days
X["PHYSHLTH"] = X["PHYSHLTH"].replace({
    77: np.nan,
    88: 0,
    99: np.nan
})

# Sleep duration
X["SLEPTIM1"] = X["SLEPTIM1"].replace({
    77: np.nan,
    99: np.nan
})

# Marital status and education
for col in ["MARITAL", "EDUCA"]:
    X[col] = X[col].replace({9: np.nan})

# Income
X["INCOME3"] = X["INCOME3"].replace({
    77: np.nan,
    99: np.nan
})

print("\nSPECIAL CODE CLEANING COMPLETED")
print("Missing values after cleaning:", X.isna().sum().sum())
# Step 9: Additional feature cleaning

# Remove constant and telephone/survey administration features
extra_exclude = [
    "SAFETIME", "CADULT1",
    "CTELNUM1", "CELLFON5", "CELLSEX1",
    "PVTRESD3", "CSTATE1", "LANDLINE",
    "_DUALUSE"
]

X = X.drop(columns=extra_exclude, errors="ignore")

# Yes/No variables where 7 and 9 are missing responses
yes_no_columns = [
    "PERSDOC3", "MEDCOST1", "CVDINFR4",
    "CVDCRHD4", "CVDSTRK3", "ASTHMA3",
    "CHCSCNC1", "CHCOCNC1", "CHCCOPD3",
    "CHCKDNY2", "HAVARTH4", "VETERAN3",
    "DEAF", "BLIND", "DIFFWALK",
    "DIFFDRES", "DIFFALON", "SMOKE100",
    "USENOW3", "ECIGNOW2", "LCSCTSC1",
    "FLUSHOT7", "PNEUVAC4", "TETANUS1",
    "HIVTST7", "HIVRISK5", "COVIDPOS",
    "DRNKANY6", "RENTHOM1"
]

for col in yes_no_columns:
    if col in X.columns:
        X[col] = X[col].replace({7: np.nan, 9: np.nan})

# Columns where 77 and 99 represent missing responses
for col in ["PRIMINSR", "_PRACE2", "_MRACE2"]:
    if col in X.columns:
        X[col] = X[col].replace({77: np.nan, 99: np.nan})

# Rebuild the feature list after removing columns
features = X.columns.tolist()

print("\nADDITIONAL CLEANING COMPLETED")
print("Final feature count:", len(features))
print("Missing values:", X.isna().sum().sum())
# Step 11: Clean remaining special response codes

# These columns use 7 and 9 for unknown/refused responses
more_missing_codes = [
    "CHECKUP1", "LASTDEN4", "RMVTETH4"
]

# Restore valid student responses (EMPLOY1 = 7)
X["EMPLOY1"] = data["EMPLOY1"].replace({9: np.nan})


for col in more_missing_codes:
    if col in X.columns:
        X[col] = X[col].replace({
            7: np.nan,
            9: np.nan
        })

# Calculated BRFSS variables where 9 means missing
calculated_columns = [
    "_RFHLTH", "_PHYS14D", "_HLTHPLN",
    "_HCVU652", "_TOTINDA", "_EXTETH3",
    "_DENVST3", "_LTASTH1", "_CASTHM1",
    "_ASTHMS1", "_HISPANC", "_RACEG22",
    "_RACEGR4", "_RFBMI5", "_CHLDCNT",
    "_EDUCAG", "_INCOMG1", "_SMOKER3",
    "_RFSMOK3", "_CURECI2", "_RFBING6",
    "_RFDRHV8", "_AIDTST4"
]

for col in calculated_columns:
    if col in X.columns:
        X[col] = X[col].replace({9: np.nan})

print("\nFINAL SPECIAL CODE CHECK")
print("Total features:", X.shape[1])
print("Missing values:", X.isna().sum().sum())
# Step 5: Split the dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining categories:")
print(y_train.value_counts())

print("\nTesting categories:")
print(y_test.value_counts())
# Step 6: Inspect special response codes

check_columns = [
    "GENHLTH",
    "PHYSHLTH",
    "SLEPTIM1",
    "EXERANY2",
    "ADDEPEV3",
    "DIABETE4",
    "MARITAL",
    "EDUCA",
    "INCOME3",
]

print("\nSPECIAL VALUE CHECK")

for col in check_columns:
    print("\nColumn:", col)
    print(X_train[col].value_counts().sort_index())
    # Step 8: Check remaining feature values

print("\nREMAINING FEATURE CHECK")

for col in features:
    if col not in check_columns:
        unique_values = X_train[col].dropna().unique()

        if len(unique_values) <= 15:
            print("\n", col)
            print(sorted(unique_values))
            # Step 10: Check missing values by feature

missing_report = X_train.isna().sum().sort_values(ascending=False)

print("\nTOP 20 FEATURES WITH MISSING VALUES:")
print(missing_report.head(20))

print("\nFEATURES WITH ALL VALUES MISSING:")
print(missing_report[missing_report == len(X_train)])

print("\nTOTAL FEATURES:", X_train.shape[1])
# Step 13: Train Logistic Regression model

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

logistic_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=500,
        class_weight="balanced"
    ))
])

print("\nTraining Logistic Regression...")

logistic_model.fit(X_train, y_train)

print("Training completed!")

# Test the model
logistic_predictions = logistic_model.predict(X_test)

print("\nLOGISTIC REGRESSION RESULTS")
print("Accuracy:", accuracy_score(y_test, logistic_predictions))
print("Macro F1:", f1_score(y_test, logistic_predictions, average="macro"))

print("\nDetailed Classification Report:")
print(classification_report(y_test, logistic_predictions))
# Step 14: Train Random Forest model

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

random_forest_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=60,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest...")

random_forest_model.fit(X_train, y_train)

print("Random Forest training completed!")

rf_predictions = random_forest_model.predict(X_test)

print("\nRANDOM FOREST RESULTS")

print("Accuracy:",
      accuracy_score(y_test, rf_predictions))

print("Macro F1:",
      f1_score(y_test, rf_predictions, average="macro"))

print("Balanced Accuracy:",
      balanced_accuracy_score(y_test, rf_predictions))

print("\nDetailed Classification Report:")
print(classification_report(y_test, rf_predictions))
# Step 16: Save trained models

import joblib

joblib.dump(
    logistic_model,
    str(Path(__file__).resolve().parents[1] / "models" / "stage3_logistic_regression.joblib")
)

joblib.dump(
    random_forest_model,
    str(Path(__file__).resolve().parents[1] / "models" / "stage3_random_forest.joblib")
)

print("\nBOTH MODELS SAVED SUCCESSFULLY!")
# Step 17: Save model comparison

from sklearn.metrics import balanced_accuracy_score

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, rf_predictions)
    ],
    
    "Macro F1": [
        f1_score(y_test, logistic_predictions, average="macro"),
        f1_score(y_test, rf_predictions, average="macro")
    ],
    "Balanced Accuracy": [
        balanced_accuracy_score(y_test, logistic_predictions),
        balanced_accuracy_score(y_test, rf_predictions)
    ]
})

comparison.to_csv(str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_model_comparison.csv"), index=False)

print("\nMODEL COMPARISON")
print(comparison)
print("\nComparison CSV saved successfully!")

