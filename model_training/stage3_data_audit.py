from pathlib import Path
import pandas as pd
import numpy as np

# Load both datasets
cleaned = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Cleaned.csv")
engineered = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Feature_Engineered.csv")

# Check dataset dimensions
print("\nDATASET COMPARISON")
print("Cleaned dataset:", cleaned.shape)
print("Feature engineered dataset:", engineered.shape)

# Check missing values
print("\nMISSING VALUES")
print("Cleaned dataset:", cleaned.isna().sum().sum())
print("Engineered dataset:", engineered.isna().sum().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print("Cleaned dataset:", cleaned.duplicated().sum())
print("Engineered dataset:", engineered.duplicated().sum())

# Check newly created features
print("\nNEWLY CREATED FEATURES")

new_columns = [
    col for col in engineered.columns
    if col not in cleaned.columns
]

print(new_columns)

# Check removed features
print("\nREMOVED FEATURES")

removed_columns = [
    col for col in cleaned.columns
    if col not in engineered.columns
]

print(removed_columns)

# Check mental health target
print("\nMENTAL HEALTH VALUES")

for name, dataset in [
    ("Cleaned", cleaned),
    ("Engineered", engineered)
]:
    if "MENTHLTH" in dataset.columns:
        print("\nDataset:", name)
        print(dataset["MENTHLTH"].value_counts(
            dropna=False
        ).sort_index())

# Check numerical feature ranges
check_columns = [
    "HHADULT",
    "CHILDREN",
    "PHYSHLTH",
    "SLEPTIM1",
    "WEIGHT2",
    "HEIGHT3",
    "_AGE80",
    "HTIN4",
    "HTM4",
    "WTKG3",
    "_BMI5",
    "DROCDY4_",
    "_DRNKWK2"
]

print("\nNUMERICAL FEATURE ANALYSIS")

for col in check_columns:

    if col in engineered.columns:

        print("\nFeature:", col)
        print("Minimum:", engineered[col].min())
        print("Maximum:", engineered[col].max())
        print("Median:", engineered[col].median())
        print("Unique values:", engineered[col].nunique())
        print("Missing:", engineered[col].isna().sum())

# Identify constant columns
print("\nCONSTANT FEATURES")

constant_columns = [
    col for col in engineered.columns
    if engineered[col].nunique() <= 1
]

print(constant_columns)

print("\nDATA AUDIT COMPLETED")
