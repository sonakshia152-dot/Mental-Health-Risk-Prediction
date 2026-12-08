from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier

# Load previously trained model
model = CatBoostClassifier()

model.load_model(str(Path(__file__).resolve().parents[1] / "models" / "stage3_corrected_catboost.cbm"))

print("Model loaded successfully")

# Get feature names
features = model.feature_names_

# Calculate feature importance
importance = model.get_feature_importance()

# Create feature importance table
feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort features from highest to lowest importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nFEATURE IMPORTANCE RESULTS")
print(feature_importance.to_string(index=False))

print("\nTOP 10 IMPORTANT FEATURES")
print(feature_importance.head(10).to_string(index=False))

print("\nBOTTOM 10 FEATURES")
print(feature_importance.tail(10).to_string(index=False))

# Save feature importance report
feature_importance.to_csv(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_feature_importance.csv"),
    index=False
)

# Plot feature importance
plt.figure(figsize=(10, 8))

top_features = feature_importance.head(20)

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("CatBoost - Top 20 Important Features")

plt.tight_layout()

plt.savefig(
    str(Path(__file__).resolve().parents[1] / "generated_results" / "stage3_feature_importance.png"),
    dpi=300
)

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")

plt.show()

