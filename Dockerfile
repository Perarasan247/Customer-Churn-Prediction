# Multi-Stage Dockerfile for Telco Churn Prediction
# This single file can build both API and Frontend images

# =============================================================================
# Base Stage - Common dependencies
# =============================================================================
FROM python:3.9-slim as base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt


# =============================================================================
# API Stage - FastAPI Backend
# =============================================================================
FROM base as api

# Copy API code
COPY src/api/ ./src/api/
COPY models/ ./models/

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=40s \
    CMD curl -f http://localhost:8000/health || exit 1

# Run API
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# =============================================================================
# Frontend Stage - Streamlit
# =============================================================================
FROM base as frontend

# Copy frontend code
COPY src/frontend/ ./src/frontend/

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit
CMD ["streamlit", "run", "src/frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]


# =============================================================================
# MLflow Stage - Model Tracking (Optional)
# =============================================================================
FROM base as mlflow

# Install only MLflow (lighter)
RUN pip install --no-cache-dir mlflow

# Create mlruns directory
RUN mkdir -p /mlruns

# Expose MLflow port
EXPOSE 5000

# Run MLflow server
CMD ["mlflow", "server", \
     "--backend-store-uri", "file:///mlruns", \
     "--default-artifact-root", "file:///mlruns", \
     "--host", "0.0.0.0", \
     "--port", "5000"]