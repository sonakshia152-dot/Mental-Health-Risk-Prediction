# Mental Health Risk Prediction - MindLens AI

## Project Overview

MindLens AI is a machine learning-based academic project designed to estimate mental wellness categories using health, lifestyle and demographic information.

## Project Objectives

- Estimate mental wellness categories using machine learning.
- Analyze health and lifestyle factors associated with mental wellness.
- Identify important features affecting model predictions.
- Promote mental wellness awareness through an interactive assessment platform.

## Dataset

- Source: CDC BRFSS 2022
- Original records: 445,132
- Original columns: 326
- Prepared records: 436,065
- Selected input features: 31
- Training records: 305,245
- Validation records: 43,607
- Testing records: 87,213

Dataset source: https://www.cdc.gov/brfss/annual_data/annual_2022.html

## Risk Categories

| Category | Poor Mental Health Days in Past 30 Days |
|---|---|
| Low | 0–5 days |
| Moderate | 6–14 days |
| High | 15–30 days |

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- KNIME
- FastAPI
- Django
- HTML, CSS and JavaScript
- MLflow
- DVC
- Docker
- Pytest
- Git and GitHub

## System Features

- Individual mental wellness assessment
- Bulk assessment using CSV files
- Downloadable CSV template
- Downloadable prediction results
- Interactive model performance dashboard
- Feature importance analysis
- Input validation
- REST API
- Docker-based deployment

## Final Model Performance

Selected Model: Threshold Optimized CatBoost

| Metric | Result |
|---|---:|
| Test Accuracy | 78.39% |
| Macro F1 Score | 53.75% |
| Balanced Accuracy | 53.97% |
| Testing Records | 87,213 |
| Input Features | 31 |

The final model was selected based on its validation Macro F1 score and improved identification of the Moderate category.

## System Testing

| Test | Result |
|---|---|
| API Unit Testing | 10 tests passed before bulk feature addition |
| Model Consistency | 100 out of 100 predictions matched |
| Bulk Assessment | 5 fictional records processed successfully |
| CSV Download | Successfully tested |
| Docker Integration | Successfully tested in the original project |

Model consistency measures agreement between the API and the trained model, not prediction accuracy.

## Project Architecture

User Interface (Django) → FastAPI Backend → Trained CatBoost Model → Mental Wellness Category

## Repository Structure

- fastapi_demo/ — Prediction API and application model
- django_project/ — Interactive website
- model_training/ — Model development and experiment scripts
- models/ — Saved model for evaluation
- evaluation_results/ — Original model performance results
- generated_results/ — Newly generated evaluation results
- notebooks/ — Data analysis notebooks
- reports/ — Stage-wise academic documentation
- data/raw/ — Original dataset location
- data/processed/ — Processed dataset location
- mlflow_tracking/ — Experiment logging script
- dvc_tracking/ — Dataset version metadata
- docker-compose.yml — Container configuration

## How to Run Using Docker

Make sure Docker Desktop is installed and running.

Clone the repository:

    git clone https://github.com/sonakshia152-dot/Mental-Health-Risk-Prediction.git

Open the project folder:

    cd Mental-Health-Risk-Prediction

Build and start the application:

    docker compose up --build -d

Open the following URLs:

- Website: http://localhost:8003
- FastAPI: http://localhost:8002
- API Documentation: http://localhost:8002/docs

To stop the application:

    docker compose down

The application uses a saved trained model. Training datasets and model retraining are not required to launch the website.

## Local Dataset Setup

Large datasets are excluded from GitHub and must be obtained separately.

Place the original dataset at:

- data/raw/brfss2022.csv

Place the processed datasets at:

- data/processed/BRFSS_2022_Cleaned.csv
- data/processed/BRFSS_2022_Feature_Engineered.csv
- data/processed/BRFSS_2022_Corrected.csv
- data/processed/BRFSS_2022_Expanded.csv

The dataset files are excluded from GitHub using .gitignore.

## Model Training Environment

The original machine learning environment uses Python 3.13.1.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the training dependencies:

    python -m pip install -r model_training/requirements.txt

For notebook execution, additionally install:

    python -m pip install notebook seaborn

Launch Jupyter Notebook:

    python -m notebook

Run these commands from the repository root.

## Reproduce Final Model Evaluation

After placing the corrected dataset in the required folder, run:

    python model_training/stage3_final_evaluation.py

The script evaluates the saved CatBoost model without retraining it.

Expected test results:

- Accuracy: 78.39%
- Macro F1 Score: 53.75%
- Balanced Accuracy: 53.97%

New evaluation outputs are saved in generated_results. Original evaluation results are preserved in evaluation_results.

## Experiment Tracking Using MLflow

MLflow was used to record the final model parameters, evaluation metrics and artifacts.

Install the required dependencies:

    python -m pip install -r mlflow_tracking/requirements.txt

Start the MLflow server:

    mlflow server --host 127.0.0.1 --port 5000

In a separate terminal, run:

    python mlflow_tracking/log_mindlens.py

Open the MLflow dashboard:

http://127.0.0.1:5000

The logging script records previously calculated results and existing model artifacts.

## Data Versioning Using DVC

DVC was used to track the corrected BRFSS dataset locally.

Dataset: BRFSS_2022_Corrected.csv

MD5 checksum:

    c05ca8f5d9ae7168b50934fd75a7768d

The corrected dataset checksum has been verified against the original DVC metadata.

Remote DVC storage has not been configured. The repository preserves the dataset version metadata, while the actual dataset is provided separately.

## Project Development Stages

- Stage 1: Problem identification, objectives and dataset selection.
- Stage 2: Data preprocessing, exploratory data analysis, dimensionality reduction and statistical analysis.
- Stage 3: Model development, comparison and optimization.
- Stage 4: Final evaluation, application integration, testing and synthesis.

## Reproducibility Notes

- Training scripts use repository-relative dataset and model paths.
- The notebooks were originally developed using Google Colab and have been adapted for local dataset loading.
- Earlier model experiments used different evaluation splits. Their results are not directly comparable with all later validation experiments.
- Full execution of the reorganized repository in a fresh environment has not yet been independently verified.

## Limitations

- The dataset is imbalanced.
- Moderate category prediction requires improvement.
- The dataset represents the US population.
- The model has not been validated for the Indian population.
- Survey responses are self-reported.
- Demographic fairness requires further evaluation.
- Feature importance indicates predictive associations, not causation.
- The model estimates survey-based categories rather than future mental illness.

## Ethical Considerations

- Protect sensitive personal and health-related information.
- Use fictional or anonymous records for demonstrations.
- Avoid using model predictions as medical diagnoses.
- Communicate model limitations clearly to users.

## Future Scope

- Improve Moderate and High category identification.
- Evaluate performance across demographic groups.
- Validate the model using population-specific datasets.
- Improve model explainability.
- Strengthen privacy and security before real-world deployment.

## References

- CDC BRFSS: https://www.cdc.gov/brfss/
- Scikit-learn: https://scikit-learn.org/
- CatBoost: https://catboost.ai/
- XGBoost: https://xgboost.readthedocs.io/
- LightGBM: https://lightgbm.readthedocs.io/
- FastAPI: https://fastapi.tiangolo.com/
- Django: https://www.djangoproject.com/
- MLflow: https://mlflow.org/
- DVC: https://dvc.org/
- Docker: https://docs.docker.com/

 ## Project Submission and Resources

The complete project submission includes the final report, presentation, A1 poster, source code, raw and processed datasets, stage-wise reports, and model evaluation results..

[Access Complete Project on Google Drive](https://drive.google.com/drive/folders/1LKA-mW5OaQMZiy6pAJ-NyOYjDBtpbqJL?usp=sharing)


## AI Acknowledgement

AI tools, including ChatGPT, were used for technical guidance, coding assistance, debugging and report preparation. All experimental results and performance metrics presented in this project were obtained through actual model execution and testing.

## Disclaimer

This project is an educational prototype. It is not a medical diagnostic tool or a replacement for professional mental health advice.

## Developed By

Sonakshi Agrawal

B.Tech Artificial Intelligence

Jagran Lakecity University, Bhopal
