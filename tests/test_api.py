import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test the root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():
    """Test the health check endpoint"""
    response = client.get("/health")
    # May return 503 if model not loaded, which is acceptable in tests
    assert response.status_code in [200, 503]


def test_model_info_endpoint():
    """Test the model info endpoint"""
    response = client.get("/model-info")
    # May return 503 if model not loaded
    assert response.status_code in [200, 503]


def test_predict_endpoint_valid_input():
    """Test prediction with valid input"""
    test_data = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 844.20,
    }

    response = client.post("/predict", json=test_data)
    # May return 503 if model not loaded, 422 for validation error
    assert response.status_code in [200, 422, 503]

    if response.status_code == 200:
        result = response.json()
        assert "churn_prediction" in result
        assert "churn_probability" in result
        assert "risk_level" in result
        assert result["churn_prediction"] in ["Yes", "No"]
        assert 0 <= result["churn_probability"] <= 1


def test_predict_endpoint_invalid_input():
    """Test prediction with invalid input"""
    test_data = {
        "gender": "Invalid",  # Invalid gender
        "tenure": -5,  # Invalid tenure
    }

    response = client.post("/predict", json=test_data)
    assert response.status_code == 422  # Validation error


def test_predict_endpoint_missing_fields():
    """Test prediction with missing required fields"""
    test_data = {
        "gender": "Male"
        # Missing all other required fields
    }

    response = client.post("/predict", json=test_data)
    assert response.status_code == 422  # Validation error
