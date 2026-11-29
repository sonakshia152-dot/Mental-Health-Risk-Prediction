import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


# Test 1: Homepage
def test_homepage():
    response = client.get("/")
    assert response.status_code == 200


# Test 2: API health
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["input_features"] == 31


# Test 3: Model information
def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["features"] == 31


# Test 4: Valid prediction
def test_valid_prediction():
    sample = {
        "_AGE80": 25,
        "_BMI5": 23.5,
        "GENHLTH": 2,
        "PHYSHLTH": 0,
        "SLEPTIM1": 8,
        "EXERANY2": 1,
        "ADDEPEV3": 2
    }

    response = client.post("/predict", json=sample)

    assert response.status_code == 200
    assert response.json()["predicted_category"] in [
        "Low", "Moderate", "High"
    ]


# Test 5: Missing values
def test_missing_values():
    response = client.post("/predict", json={})
    assert response.status_code == 200
    assert response.json()["predicted_category"] in [
        "Low", "Moderate", "High"
    ]


# Test 6: Invalid age
def test_invalid_age():
    response = client.post("/predict", json={"_AGE80": 10})
    assert response.status_code == 422


# Test 7: Invalid sleep hours
def test_invalid_sleep():
    response = client.post("/predict", json={"SLEPTIM1": 30})
    assert response.status_code == 422


# Test 8: Invalid BMI
def test_invalid_bmi():
    response = client.post("/predict", json={"_BMI5": -5})
    assert response.status_code == 422


# Test 9: Unexpected input
def test_unexpected_input():
    response = client.post("/predict", json={"unknown": 100})
    assert response.status_code == 422


# Test 10: Educational disclaimer
def test_disclaimer():
    response = client.post("/predict", json={"_AGE80": 25})
    assert response.status_code == 200
    assert "Not a clinical diagnosis" in response.json()["notice"]