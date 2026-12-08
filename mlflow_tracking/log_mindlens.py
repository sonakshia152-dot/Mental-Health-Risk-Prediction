import mlflow
from pathlib import Path

# Connect to MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create a separate experiment
mlflow.set_experiment(
    "MindLens AI - Mental Wellness Prediction"
)

# Locate our existing FastAPI project
project = Path(__file__).resolve().parent.parent / "fastapi_demo"

# Log the existing trained model
with mlflow.start_run(run_name="Threshold Optimized CatBoost"):

    mlflow.log_params({
        "algorithm": "CatBoost",
        "dataset": "BRFSS 2022",
        "total_records": 436065,
        "input_features": 31,
        "training_records": 305245,
        "validation_records": 43607,
        "testing_records": 87213,
        "depth": 6,
        "learning_rate": 0.1,
        "trees": 242,
        "class_weights": "SqrtBalanced",
        "moderate_multiplier": 1.4,
        "random_state": 42
    })

    # Previously calculated test metrics
    mlflow.log_metrics({
        "test_accuracy": 0.7839,
        "test_macro_f1": 0.5375,
        "test_balanced_accuracy": 0.5397
    })

    # Save existing model and evaluation files
    files = [
        "stage3_corrected_catboost.cbm",
        "stage3_final_test_results.csv",
        "stage3_final_classification_report.csv",
        "stage3_final_confusion_matrix.csv",
        "stage3_best_threshold_configuration.csv",
        "stage3_feature_importance.csv",
        "stage3_feature_importance.png",
        "stage3_model_comparison.csv"
    ]

    for filename in files:
        file_path = project / filename if filename.endswith(".cbm") else project.parent / "evaluation_results" / filename

        if file_path.exists():
            mlflow.log_artifact(str(file_path))
            print("Logged:", filename)
        else:
            print("File not found:", filename)

    mlflow.set_tags({
        "project": "MindLens AI",
        "framework": "CatBoost",
        "purpose": "Academic prototype",
        "run_type": "Retrospective experiment logging",
        "clinical_validation": "Not validated"
    })

print("MindLens AI experiment logged successfully!")
