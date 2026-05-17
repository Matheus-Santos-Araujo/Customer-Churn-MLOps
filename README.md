# Customer Churn Prediction — End-to-End Data Science & MLOps Project

## Overview

This project presents a complete end-to-end Machine Learning pipeline focused on **customer churn prediction**.

The objective is to identify customers with high probability of cancellation using exploratory data analysis, feature engineering, machine learning models, experiment tracking, and deployment with FastAPI and Docker.

The project was designed to simulate a real-world industry workflow, covering both **Data Science** and **MLOps** practices.

---

# Business Problem

Customer churn directly impacts company revenue and growth.

By predicting which customers are more likely to leave, businesses can:

* Improve customer retention
* Reduce financial losses
* Optimize marketing campaigns
* Create proactive retention strategies

This project aims to build a predictive system capable of supporting those decisions.

---

# Project Architecture

```text id="5w69k7"
Notebook (EDA + ML)
        ↓
Feature Engineering
        ↓
Model Training
        ↓
GridSearchCV + MLflow
        ↓
Serialized Model (.pkl)
        ↓
FastAPI REST API
        ↓
Docker Container
```

---

# Technologies Used

## Data Science

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost
* SHAP explainability

## MLOps & Deployment

* MLflow
* FastAPI
* Docker
* Pickle
* Uvicorn

## Development Environment

* WSL2
* VSCode
* Git/GitHub

---

# Dataset

Dataset used:

[IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn?utm_source=chatgpt.com)

The dataset contains customer information such as:

* Demographics
* Contract type
* Internet services
* Monthly charges
* Tenure
* Payment methods
* Churn status

---

# Project Structure

```text id="rrwguv"
customer-churn-mlops/
│
├── data/
│   ├── raw/
│   ├── processed/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling_mlflow.ipynb
│
├── artifacts/
│   ├── model.pkl
│   ├── scaler.pkl
│
├── app/
│   ├── main.py
│   ├── predictor.py
│   ├── schemas.py
│
├── mlruns/
│
├── tests/
│
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Exploratory Data Analysis (EDA)

The EDA phase includes:

* Data inspection
* Missing value analysis
* Statistical summaries
* Univariate analysis
* Bivariate analysis
* Correlation analysis
* Business-oriented storytelling

Examples of insights:

* Customers with month-to-month contracts tend to churn more frequently
* Long-term customers have lower churn probability
* High monthly charges may increase cancellation risk

---

# Feature Engineering

Several preprocessing and transformation techniques were applied:

* Missing value handling
* Encoding categorical variables
* Numerical scaling
* Feature creation
* Scikit-learn pipelines

Examples:

```python id="6a8f4w"
df["ChargesPerMonth"] = df["TotalCharges"] / (df["tenure"] + 1)
```

---

# Machine Learning Models

The following models were evaluated:

* Logistic Regression
* Random Forest
* MLP
* XGBoost

---

# Hyperparameter Tuning

Hyperparameter optimization was performed using:

```python id="1s3qgj"
GridSearchCV
```

This allowed systematic evaluation of multiple parameter combinations to improve model performance.

---

# Experiment Tracking with MLflow

The project uses [MLflow](https://mlflow.org/?utm_source=chatgpt.com) for:

* Parameter tracking
* Metric logging
* Model versioning
* Experiment comparison

Example:

```python id="tst2i5"
with mlflow.start_run():

    mlflow.log_param("model", "RandomForest")

    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(model, "model")
```

---

# Model Serialization

The trained model is exported using Pickle:

```python id="9k2f4g"
pickle.dump(model, open("artifacts/model.pkl", "wb"))
```

This enables the model to be loaded later by the API for inference.

---

# FastAPI Deployment

The trained model is served using [FastAPI](https://fastapi.tiangolo.com/?utm_source=chatgpt.com).

Main features:

* REST API
* Real-time predictions
* Pydantic validation
* Automatic Swagger documentation

Run locally:

```bash id="63q6rt"
uvicorn app.main:app --reload
```

Swagger UI:

```text id="8vxg76"
http://localhost:8000/docs
```

---

# Dockerization

The API is fully containerized using [Docker](https://www.docker.com/?utm_source=chatgpt.com).

Build image:

```bash id="6jz5i2"
docker build -t churn-api .
```

Run container:

```bash id="7l6uz9"
docker run -p 8000:8000 churn-api
```

---

# Example API Response

```json id="lb0v1m"
{
    "prediction": 1
}
```

Where:

* `1` = customer likely to churn
* `0` = customer likely to remain

---

# Skills Demonstrated

This project demonstrates practical experience with:

## Data Science

* Exploratory Data Analysis
* Statistical reasoning
* Feature Engineering
* Model Evaluation
* Hyperparameter Tuning
* Machine Learning Pipelines
* Interpretability

## MLOps

* Experiment Tracking
* Model Serialization
* REST APIs
* Docker Containers
* Reproducible Environments
* Deployment Workflow
* Logging
* DVC integration

---

# Future Improvements

Possible future enhancements:

* CI/CD pipelines
* Cloud deployment
* Automated retraining
* Monitoring and drift detection
* Unit and integration tests
* Airflow pipelines

---

# Author

Matheus — AI & Machine Learning Researcher

Areas of interest:

* Reinforcement Learning
* Deep Learning
* Computer Vision
* MLOps
* Explainable AI

---

# Contact

## GitHub

https://github.com/matheus-santos-araujo

## LinkedIn

https://www.linkedin.com/in/matheus-ara%C3%BAjo-msc-55a64912b/
