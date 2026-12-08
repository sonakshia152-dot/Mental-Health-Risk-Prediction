from pathlib import Path
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "raw" / "brfss2022.csv",
    low_memory=False
)

print("Original dataset shape:", df.shape)

data = df.copy()

# ==========================================
# TARGET VARIABLE PREPARATION
# ==========================================

data["MENTHLTH"] = data["MENTHLTH"].replace({
    88: 0,
    77: np.nan,
    99: np.nan
})

data = data[
    data["MENTHLTH"].between(0, 30)
].copy()

data["Risk_Category"] = pd.cut(
    data["MENTHLTH"],
    bins=[-1, 5, 14, 30],
    labels=["Low", "Moderate", "High"]
)

# ==========================================
# NUMERICAL FEATURE CLEANING
# ==========================================

data["PHYSHLTH"] = data["PHYSHLTH"].replace({
    88: 0,
    77: np.nan,
    99: np.nan
})

data["PHYSHLTH"] = data["PHYSHLTH"].where(
    data["PHYSHLTH"].between(0, 30)
)

data["SLEPTIM1"] = data["SLEPTIM1"].where(
    data["SLEPTIM1"].between(1, 24)
)

data["_BMI5"] = data["_BMI5"] / 100

data["_AGE80"] = data["_AGE80"].where(
    data["_AGE80"].between(18, 80)
)

data["CHILDREN"] = data["CHILDREN"].replace({
    5.397605346934028e-79: 0,
    88: 0,
    99: np.nan
})

data["CHILDREN"] = data["CHILDREN"].where(
    data["CHILDREN"].between(0, 87)
)

numerical_features = [
    "PHYSHLTH",
    "SLEPTIM1",
    "_BMI5",
    "_AGE80",
    "CHILDREN"
]

# ==========================================
# ORIGINAL CATEGORICAL FEATURES
# ==========================================

valid_categories = {
    "GENHLTH": [1, 2, 3, 4, 5],
    "ADDEPEV3": [1, 2],
    "EXERANY2": [1, 2],
    "EMPLOY1": list(range(1, 9)),
    "INCOME3": list(range(1, 12)),
    "MARITAL": list(range(1, 7)),
    "EDUCA": list(range(1, 7)),
    "MEDCOST1": [1, 2],
    "DIFFALON": [1, 2],
    "SMOKE100": [1, 2],
    "DIABETE4": [1, 2, 3, 4],
    "ASTHMA3": [1, 2],
    "CVDINFR4": [1, 2],
    "CVDCRHD4": [1, 2],
    "CVDSTRK3": [1, 2],
    "CHCCOPD3": [1, 2],
    "CHCKDNY2": [1, 2],
    "HAVARTH4": [1, 2],
    "CHCSCNC1": [1, 2],
    "CHCOCNC1": [1, 2],
    "DEAF": [1, 2],
    "BLIND": [1, 2],
    "DIFFWALK": [1, 2],
    "DIFFDRES": [1, 2],
    "VETERAN3": [1, 2],
    "RENTHOM1": [1, 2, 3]
}

# ==========================================
# ADDITIONAL VERIFIED FEATURES
# ==========================================

expanded_categories = {
    "PERSDOC3": [1, 2, 3],
    "CHECKUP1": [1, 2, 3, 4, 8],
    "ECIGNOW2": [1, 2, 3, 4],
    "USENOW3": [1, 2, 3],
    "COVIDPOS": [1, 2, 3]
}

valid_categories.update(expanded_categories)

# Clean all categorical features
for col, valid_values in valid_categories.items():

    data[col] = pd.to_numeric(
        data[col], errors="coerce"
    )

    data[col] = data[col].where(
        data[col].isin(valid_values)
    )

categorical_features = list(
    valid_categories.keys()
)

# ==========================================
# FINAL FEATURE SELECTION
# ==========================================

selected_features = (
    numerical_features + categorical_features
)

final_data = data[
    selected_features + ["Risk_Category"]
].copy()

# ==========================================
# DATA VALIDATION
# ==========================================

assert len(final_data) == 436065

assert final_data["Risk_Category"].isna().sum() == 0

assert "MENTHLTH" not in final_data.columns

assert "_MENT14D" not in final_data.columns

# ==========================================
# FEATURE QUALITY REPORT
# ==========================================

feature_quality = pd.DataFrame({
    "Feature": selected_features,

    "Missing_Count":
        final_data[selected_features].isna().sum().values,

    "Missing_Percentage":
        (
            final_data[selected_features].isna().mean()
            * 100
        ).round(2).values
})

print("\nADDITIONAL FEATURE QUALITY")

print(
    feature_quality[
        feature_quality["Feature"].isin(
            expanded_categories.keys()
        )
    ].to_string(index=False)
)

print("\nFINAL DATASET DETAILS")

print("Total records:", len(final_data))

print("Numerical features:",
      len(numerical_features))

print("Categorical features:",
      len(categorical_features))

print("Total input features:",
      len(selected_features))

print("Final dataset shape:",
      final_data.shape)

print("\nCLASS DISTRIBUTION")

print(final_data["Risk_Category"].value_counts())

# ==========================================
# SAVE EXPANDED DATASET
# ==========================================

final_data.to_csv(
    Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Expanded.csv",
    index=False
)

feature_quality.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_expanded_feature_report.csv"),
    index=False
)

print("\nFILES SAVED SUCCESSFULLY")

print("EXPANDED PREPROCESSING COMPLETED")
# Recover the original 31-feature dataset

corrected_data = final_data.drop(
    columns=[
        "PERSDOC3",
        "CHECKUP1",
        "ECIGNOW2",
        "USENOW3",
        "COVIDPOS"
    ]
)

assert corrected_data.shape == (436065, 32)

corrected_data.to_csv(
    Path(__file__).resolve().parents[1] / "data" / "processed" / "BRFSS_2022_Corrected.csv",
    index=False
)

print("\nCORRECTED DATASET RECOVERED")
print("Dataset shape:", corrected_data.shape)


