from pathlib import Path
import pandas as pd

# Load original dataset
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "raw" / "brfss2022.csv", low_memory=False)

print("\nORIGINAL DATASET DETAILS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Total missing values:", df.isna().sum().sum())

print("\nCOLUMNS WITH MOST MISSING VALUES")
print(df.isna().sum().sort_values(ascending=False).head(20))

# Check important features
columns = [
    "MENTHLTH",
    "HHADULT",
    "CHILDREN",
    "PHYSHLTH",
    "SLEPTIM1",
    "WEIGHT2",
    "HEIGHT3",
    "_BMI5",
    "DROCDY4_",
    "_DRNKWK2"
]

print("\nORIGINAL FEATURE ANALYSIS")

for col in columns:

    if col in df.columns:

        print("\nFeature:", col)
        print("Missing values:", df[col].isna().sum())
        print("Minimum:", df[col].min())
        print("Maximum:", df[col].max())
        print("Median:", df[col].median())

        print("Most frequent values:")
        print(df[col].value_counts(dropna=False).head(10))

print("\nORIGINAL DATA AUDIT COMPLETED")
# ==========================================
# COMPLETE FEATURE QUALITY ANALYSIS
# ==========================================

feature_report = pd.DataFrame({
    "Feature": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Count": df.isna().sum().values,
    "Missing_Percentage": (
        df.isna().mean() * 100
    ).round(2).values,
    "Unique_Values": df.nunique().values
})

# Sort by missing percentage
feature_report = feature_report.sort_values(
    "Missing_Percentage"
)

# Save complete feature report
feature_report.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_raw_feature_report.csv"),
    index=False
)

print("\nFEATURE QUALITY SUMMARY")

print("Total features:", len(feature_report))

print("Features with no missing values:",
      (feature_report["Missing_Count"] == 0).sum())

print("Features with 0-10% missing:",
      (feature_report["Missing_Percentage"] <= 10).sum())

print("Features with 0-30% missing:",
      (feature_report["Missing_Percentage"] <= 30).sum())

print("Features with 0-50% missing:",
      (feature_report["Missing_Percentage"] <= 50).sum())

print("Features with more than 50% missing:",
      (feature_report["Missing_Percentage"] > 50).sum())

print("Features with 100% missing:",
      (feature_report["Missing_Count"] == len(df)).sum())

print("\nFEATURES WITH UP TO 30% MISSING VALUES")

selected = feature_report[
    feature_report["Missing_Percentage"] <= 30
]

print(selected.to_string(index=False))

print("\nFEATURE REPORT SAVED SUCCESSFULLY")

