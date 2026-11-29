# Mental Health Risk Prediction - MindLens AI

## AI-Based Mental Health Risk Prediction System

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

## Risk Categories

| Category | Poor Mental Health Days in Past 30 Days |
|---|---|
| Low | 0-5 days |
| Moderate | 6-14 days |
| High | 15-30 days |

## Technologies Used

- Python
- Pandas and NumPy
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
| Docker Integration | Successfully tested |

Model consistency measures agreement between the API and the trained model, not prediction accuracy.

## Project Architecture

User Interface (Django)
        |
        v
FastAPI Backend
        |
        v
Trained CatBoost Model
        |
        v
Mental Wellness Category

## Repository Structure

- fastapi_demo: Prediction API and final trained model
- django_project: Interactive website
- model_training: Model development and experiment scripts
- evaluation_results: Model performance results
- notebooks: Data analysis notebooks
- reports: Academic project documentation
- mlflow_tracking: Experiment logging script
- dvc_tracking: Dataset version metadata
- docker-compose.yml: Container configuration

## How to Run Using Docker

Make sure Docker Desktop is installed and running.

```bash
docker compose up --build -d
```

Open the following URLs:

- Website: http://localhost:8003
- FastAPI: http://localhost:8002
- API Documentation: http://localhost:8002/docs

To stop the application:

```bash
docker compose down
```

## Experiment Tracking and Data Versioning

MLflow was used to record the final model parameters, evaluation metrics and artifacts.

DVC was used to track the corrected BRFSS dataset locally. Remote DVC storage has not been configured.

Large datasets are not included in this repository. Training and model verification scripts require separate dataset preparation and may require local path adjustments.

Dataset source:
https://www.cdc.gov/brfss/annual_data/annual_2022.html

## Limitations

- The dataset is imbalanced.
- Moderate category prediction requires improvement.
- The dataset represents the US population.
- The model has not been validated for the Indian population.
- Demographic fairness requires further evaluation.
- The model estimates survey-based categories rather than future mental illness.

## Disclaimer

This project is an educational prototype. It is not a medical diagnostic tool or a replacement for professional mental health advice.

## Developed By

Sonakshi Agrawal

B.Tech Artificial Intelligence

Jagran Lakecity University, Bhopal

