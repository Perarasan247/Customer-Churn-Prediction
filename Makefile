.PHONY: help install clean test run-api run-frontend run-mlflow docker-build docker-up docker-down

help:
	@echo "Telco Churn Prediction - Available Commands"
	@echo "============================================"
	@echo "install         - Install all dependencies"
	@echo "clean           - Remove generated files and caches"
	@echo "test            - Run tests"
	@echo "run-api         - Run FastAPI backend locally"
	@echo "run-frontend    - Run Streamlit frontend locally"
	@echo "run-mlflow      - Run MLflow UI"
	@echo "docker-build    - Build Docker images"
	@echo "docker-up       - Start Docker containers"
	@echo "docker-down     - Stop Docker containers"
	@echo "preprocess      - Run data preprocessing"
	@echo "train           - Train models"

install:
	pip install -r requirements.txt

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage

test:
	pytest tests/ -v --cov=src --cov-report=html

run-api:
	cd src/api && uvicorn main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd src/frontend && streamlit run app.py

run-mlflow:
	mlflow ui --backend-store-uri file:./mlruns --port 5000

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

preprocess:
	cd notebooks && python 01_data_preprocessing_eda.py

train:
	cd notebooks && python 02_model_training.py

setup:
	mkdir -p data/raw data/processed models mlruns
	cp .env.example .env
	@echo "Setup complete! Don't forget to:"
	@echo "1. Place your dataset in data/raw/"
	@echo "2. Update .env with your configuration"
	@echo "3. Run 'make install' to install dependencies"

all: clean install test

.DEFAULT_GOAL := help