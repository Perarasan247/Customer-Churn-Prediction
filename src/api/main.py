from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import json
import numpy as np
import pandas as pd
from typing import Optional
import os

# Initialize FastAPI app
app = FastAPI(
    title="Telco Churn Prediction API",
    description="API for predicting customer churn in telecommunications",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scaler
MODEL_PATH = os.getenv(
    "MODEL_PATH", "P:\\Customer Churn Prediction\\models\\best_model.pkl"
)
SCALER_PATH = os.getenv(
    "SCALER_PATH", "P:\\Customer Churn Prediction\\models\\scaler.pkl"
)
MODEL_INFO_PATH = os.getenv(
    "MODEL_INFO_PATH", "P:\\Customer Churn Prediction\\models\\model_info.json"
)

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(MODEL_INFO_PATH, "r") as f:
        model_info = json.load(f)
    print("✅ Model, scaler, and model info loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None
    model_info = None


# Input schema
class CustomerInput(BaseModel):
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., description="0 or 1")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., ge=0, description="Number of months")
    PhoneService: str = Field(..., description="Yes or No")
    MultipleLines: str = Field(..., description="Yes, No, or No phone service")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(..., description="Yes, No, or No internet service")
    OnlineBackup: str = Field(..., description="Yes, No, or No internet service")
    DeviceProtection: str = Field(..., description="Yes, No, or No internet service")
    TechSupport: str = Field(..., description="Yes, No, or No internet service")
    StreamingTV: str = Field(..., description="Yes, No, or No internet service")
    StreamingMovies: str = Field(..., description="Yes, No, or No internet service")
    Contract: str = Field(..., description="Month-to-month, One year, or Two year")
    PaperlessBilling: str = Field(..., description="Yes or No")
    PaymentMethod: str = Field(
        ...,
        description="Electronic check, Mailed check, Bank transfer (automatic), or Credit card (automatic)",
    )
    MonthlyCharges: float = Field(..., ge=0, description="Monthly charge amount")
    TotalCharges: float = Field(..., ge=0, description="Total charge amount")

    class Config:
        schema_extra = {
            "example": {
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
        }


# Output schema
class PredictionOutput(BaseModel):
    churn_prediction: str
    churn_probability: float
    risk_level: str
    confidence: float


def preprocess_input(customer: CustomerInput) -> pd.DataFrame:
    """Preprocess customer input to match training data format"""

    # Create initial dataframe
    data = {
        "gender": customer.gender,
        "SeniorCitizen": customer.SeniorCitizen,
        "Partner": customer.Partner,
        "Dependents": customer.Dependents,
        "tenure": customer.tenure,
        "PhoneService": customer.PhoneService,
        "MultipleLines": customer.MultipleLines,
        "InternetService": customer.InternetService,
        "OnlineSecurity": customer.OnlineSecurity,
        "OnlineBackup": customer.OnlineBackup,
        "DeviceProtection": customer.DeviceProtection,
        "TechSupport": customer.TechSupport,
        "StreamingTV": customer.StreamingTV,
        "StreamingMovies": customer.StreamingMovies,
        "Contract": customer.Contract,
        "PaperlessBilling": customer.PaperlessBilling,
        "PaymentMethod": customer.PaymentMethod,
        "MonthlyCharges": customer.MonthlyCharges,
        "TotalCharges": customer.TotalCharges,
    }

    df = pd.DataFrame([data])

    # Binary encoding
    binary_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
    ]
    df[binary_cols] = df[binary_cols].replace(
        {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    )

    # One-hot encoding
    multi_cat_cols = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]

    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

    # Convert boolean to int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Ensure all expected features are present
    expected_features = model_info["features"]
    for feature in expected_features:
        if feature not in df.columns:
            df[feature] = 0

    # Reorder columns to match training
    df = df[expected_features]

    return df


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Telco Churn Prediction API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None,
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model": "loaded"}


@app.post("/predict", response_model=PredictionOutput)
def predict_churn(customer: CustomerInput):
    """
    Predict customer churn based on input features
    """
    if model is None or scaler is None or model_info is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess input
        input_df = preprocess_input(customer)

        # Get prediction probability
        churn_proba = model.predict_proba(input_df)[0, 1]

        # Use threshold from model_info
        threshold = model_info.get("threshold", 0.5)
        churn_prediction = "Yes" if churn_proba >= threshold else "No"

        # Determine risk level
        if churn_proba >= 0.7:
            risk_level = "High"
        elif churn_proba >= 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # Calculate confidence (distance from threshold)
        confidence = abs(churn_proba - threshold) / threshold
        confidence = min(confidence, 1.0)  # Cap at 1.0

        return PredictionOutput(
            churn_prediction=churn_prediction,
            churn_probability=round(float(churn_proba), 4),
            risk_level=risk_level,
            confidence=round(float(confidence), 4),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/model-info")
def get_model_info():
    """Get information about the loaded model"""
    if model_info is None:
        raise HTTPException(status_code=503, detail="Model info not loaded")

    return {
        "model_type": model_info.get("model_type", "Unknown"),
        "threshold": model_info.get("threshold", 0.5),
        "num_features": len(model_info.get("features", [])),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
