# ChurnGuard AI — End-to-End Customer Churn Prediction System

> \*\*GTU ML Internship · Month 4 Project\*\* | Option 2: Customer Churn Prediction  
> A production-ready machine learning pipeline that predicts which telecom customers are at risk of churning — with a web interface, REST API, full test suite, and deployment guide.

\---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem Statement](#business-problem-statement)
3. [Quick Start](#quick-start)
4. [Project Structure](#project-structure)
5. [Data Dictionary](#data-dictionary)
6. [Methodology](#methodology)
7. [Model Performance Analysis](#model-performance-analysis)
8. [Feature Importance Interpretation](#feature-importance-interpretation)
9. [Web Interface \& API](#web-interface--api)
10. [Deployment Guide](#deployment-guide)
11. [API Documentation](#api-documentation)
12. [Testing](#testing)
13. [Analysis Questions Answered](#analysis-questions-answered)
14. [Troubleshooting Guide](#troubleshooting-guide)
15. **Screenshots**

\---

## Project Overview

ChurnGuard AI is a complete machine learning system for predicting customer churn in a telecom business context. The system covers every stage of the ML lifecycle:

* **Data generation** — synthetic 7,043-customer dataset modelled on real Telco churn patterns
* **Preprocessing** — automated cleaning, imputation, encoding, and scaling pipeline
* **Feature engineering** — 7 domain-driven derived features on top of 20 raw inputs
* **Model comparison** — 4 algorithms trained and evaluated with 6 metrics each
* **Hyperparameter tuning** — RandomizedSearchCV on the best-performing model
* **Web interface** — polished Flask app with form-based prediction and result visualization
* **REST API** — JSON endpoints for single and batch predictions
* **Model persistence** — versioned `.pkl` files with JSON metadata
* **Testing** — 56 unit and integration tests across preprocessing, model, and API layers

\---

## Business Problem Statement

**Problem:** A telecom company loses significant annual revenue when customers leave (churn). Identifying at-risk customers *before* they leave allows the retention team to intervene with targeted offers.

**Goal:** Build a binary classifier that predicts whether a customer will churn (1) or stay (0), and provide risk-tiered recommendations to the retention team.

**Success Criteria:**

* ROC-AUC ≥ 0.75 on held-out test set
* F1-Score ≥ 0.65
* Actionable risk tiers with specific retention recommendations
* Web interface for non-technical staff to query the model

**Business Impact:**

* Average revenue per user (ARPU): \~$65/month
* Customer lifetime if retained: 24+ months
* Preventing one churn = $1,560 in protected lifetime revenue
* Model enables proactive outreach to the \~33% of at-risk customers

\---

## Quick Start

### Prerequisites

* Python 3.9+
* pip

### Installation

```bash
# 1. Clone / extract project
cd customer\_churn\_ml

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\\Scripts\\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full training pipeline (generates data → trains all models)
python scripts/train\_pipeline.py

# 5. Start the web application
python -m flask --app src.web\_app run --port 5000

# 6. Open browser
open http://localhost:5000
```

### Run Tests

```bash
python -m pytest tests/ -v
# Expected: 56 passed
```

\---

## Project Structure

```
customer\_churn\_ml/
├── README.md                       ← This file
├── requirements.txt                ← All Python dependencies
│
├── config/
│   └── config.yaml                 ← All tunable parameters (no magic numbers in code)
│
├── data/
│   ├── raw/
│   │   └── customer\_data.csv       ← Raw 7,043-row synthetic dataset
│   ├── processed/                  ← (generated) scaled/encoded features
│   └── eda/                        ← (generated) EDA CSV reports
│       ├── numerical\_summary.csv
│       ├── churn\_by\_category.csv
│       └── correlation\_matrix.csv
│
├── src/
│   ├── \_\_init\_\_.py
│   ├── data\_preprocessing.py       ← DataLoader, FeatureEngineer, ChurnPreprocessor
│   ├── model\_training.py           ← 4 algorithms, evaluator, tuner, registry
│   ├── model\_inference.py          ← ChurnInferenceEngine, PredictionResult
│   └── web\_app.py                  ← Flask app factory + all routes
│
├── models/                         ← (generated after training)
│   ├── best\_model.pkl              ← Best fitted estimator
│   ├── preprocessor.pkl            ← Fitted ChurnPreprocessor
│   ├── model\_metadata.json         ← Training run metadata
│   ├── feature\_importance.csv      ← Top features ranked by importance
│   └── \*.pkl                       ← Versioned copies of all models
│
├── templates/
│   ├── index.html                  ← Prediction form page
│   └── result.html                 ← Result display page
│
├── static/
│   ├── css/style.css               ← Dark editorial design system
│   └── js/app.js                   ← Form UX + result animations
│
├── tests/
│   ├── test\_preprocessing.py       ← 18 unit tests for data pipeline
│   ├── test\_model.py               ← 22 unit tests for ML components
│   └── test\_api.py                 ← 16 integration tests for Flask API
│
├── scripts/
│   ├── generate\_data.py            ← Synthetic dataset generator
│   └── train\_pipeline.py           ← End-to-end training orchestrator
│
└── docs/                           ← Extended technical documentation
```

\---

## Data Dictionary

|Column|Type|Description|Values|
|-|-|-|-|
|customerID|string|Unique customer identifier|CUST-000001 …|
|gender|categorical|Customer gender|Male, Female|
|SeniorCitizen|binary|Whether customer is 65+|0, 1|
|Partner|categorical|Has a partner|Yes, No|
|Dependents|categorical|Has dependents|Yes, No|
|tenure|integer|Months with company|0–72|
|PhoneService|categorical|Phone line subscription|Yes, No|
|MultipleLines|categorical|Multiple phone lines|Yes, No, No phone service|
|InternetService|categorical|Internet subscription type|DSL, Fiber optic, No|
|OnlineSecurity|categorical|Online security add-on|Yes, No, No internet service|
|OnlineBackup|categorical|Online backup add-on|Yes, No, No internet service|
|DeviceProtection|categorical|Device protection add-on|Yes, No, No internet service|
|TechSupport|categorical|Tech support add-on|Yes, No, No internet service|
|StreamingTV|categorical|TV streaming add-on|Yes, No, No internet service|
|StreamingMovies|categorical|Movie streaming add-on|Yes, No, No internet service|
|Contract|categorical|Contract duration|Month-to-month, One year, Two year|
|PaperlessBilling|categorical|Paperless billing enrolled|Yes, No|
|PaymentMethod|categorical|How customer pays|Electronic check, Mailed check, Bank transfer, Credit card|
|MonthlyCharges|float|Monthly bill amount|$18–$120|
|TotalCharges|float|Cumulative billing total|$18–$8,000+|
|**Churn**|**binary**|**Target: did customer leave?**|**0 = No, 1 = Yes**|

### Engineered Features

|Feature|Formula|Business Meaning|
|-|-|-|
|NumServices|Count of active add-ons|Measures engagement breadth|
|AvgMonthlyCharge|TotalCharges / tenure|Detects price creep over time|
|ChargesPerService|MonthlyCharges / NumServices|Service value perception|
|TenureGroup|Ordinal bucket 0–4|New vs. loyal customer segment|
|HasMultiServices|NumServices ≥ 3|Multi-service engagement flag|
|HighValueCustomer|MonthlyCharges > 75th pct|High-revenue customer flag|
|ContractScore|0=M2M, 1=1yr, 2=2yr|Contract stability score|

\---

## Methodology

### 1\. Data Preprocessing Pipeline

```
Raw CSV
  → DataLoader.validate()     (fix types, impute NaN TotalCharges, encode target)
  → FeatureEngineer.fit\_transform()   (create 7 derived features)
  → ColumnTransformer
      ├─ Numerical: SimpleImputer(median) → RobustScaler
      └─ Categorical: SimpleImputer(constant) → OneHotEncoder
  → Stratified 65/15/20 train/val/test split
```

**Class imbalance:** The dataset has \~33% churn rate (mild imbalance). Handled by:

* `class\_weight="balanced"` in Logistic Regression and Random Forest
* `scale\_pos\_weight=3` in XGBoost
* ROC-AUC and PR-AUC as primary metrics (both robust to imbalance)

### 2\. Algorithms Compared

|Algorithm|Why Chosen|
|-|-|
|Logistic Regression|Interpretable linear baseline; fast; calibrated probabilities|
|Random Forest|Non-linear, handles interactions; built-in feature importance|
|XGBoost|State-of-the-art gradient boosting; excellent on tabular data|
|Gradient Boosting|sklearn native GB; comparison to XGBoost implementation|

### 3\. Evaluation Strategy

* **Primary metric:** ROC-AUC (threshold-independent, handles imbalance well)
* **Secondary metrics:** F1-Score, Precision, Recall, PR-AUC, Accuracy
* **Validation:** 5-fold stratified cross-validation on training set
* **Final evaluation:** Held-out 20% test set (never seen during training or tuning)
* **Hyperparameter tuning:** RandomizedSearchCV (20 iterations, 5-fold CV) on best model

\---

## Model Performance Analysis

### Validation Set Results

|Model|Accuracy|F1-Score|ROC-AUC|PR-AUC|CV AUC|
|-|-|-|-|-|-|
|Logistic Regression|74.27%|0.6699|**0.8312**|0.6968|0.834±0.012|
|**Random Forest** ★|75.50%|0.6588|**0.8392**|**0.7001**|0.827±0.013|
|XGBoost|74.74%|0.6740|0.8377|0.6927|0.814±0.011|
|Gradient Boosting|75.97%|0.6080|0.8386|0.6947|0.824±0.012|

★ **Best model: Random Forest** (highest ROC-AUC + PR-AUC on validation set)

### Final Test Set — Random Forest (Tuned)

|Metric|Score|Interpretation|
|-|-|-|
|Accuracy|73.31%|Correctly classifies 73% of customers|
|Precision|56.96%|Of predicted churners, 57% actually churn|
|Recall|75.49%|Catches 75% of all actual churners|
|F1-Score|64.93%|Balanced precision-recall tradeoff|
|**ROC-AUC**|**82.91%**|Strong discriminative power|
|PR-AUC|69.20%|Good precision-recall curve area|

**Confusion Matrix (Test Set — 1,409 customers):**

```
                Predicted: Stay    Predicted: Churn
Actual: Stay         685               263        ← 263 false alarms
Actual: Churn        113               348        ← catches 75.5% of churners
```

**Business interpretation:** For every 100 customers the model flags as "at-risk", 57 actually churn — a 2.2× lift over random. The model catches 75.5% of all churners, missing only \~113 per 1,409 customers.

\---

## Feature Importance Interpretation

Top features by Random Forest importance (total importance coverage: 87.5%):

|Rank|Feature|Importance|Insight|
|-|-|-|-|
|1|Contract\_Month-to-month|18.1%|M2M contract is the strongest churn signal|
|2|ContractScore|16.7%|Engineered feature confirms contract impact|
|3|Contract\_Two year|14.9%|Long contract strongly reduces churn risk|
|4|AvgMonthlyCharge|5.2%|Price sensitivity over lifetime|
|5|TotalCharges|5.1%|Lifetime value proxy|
|6|tenure|4.6%|Newer customers churn more|
|7|MonthlyCharges|4.3%|Monthly bill amount|
|8|ChargesPerService|4.1%|Value perception per service|
|9|Contract\_One year|2.4%|Medium-term contracts moderate risk|
|10|TenureGroup|2.3%|New-vs-loyal segment effect|

**Key business insights:**

1. **Contract type dominates** — customers on month-to-month contracts are \~3× more likely to churn than those on 2-year contracts. The single highest-impact retention action is locking customers into longer contracts.
2. **Tenure is protective** — the longer a customer has been with the company, the more sticky they become. The first 6 months are the highest-risk window.
3. **Engineered features add value** — `ContractScore` and `AvgMonthlyCharge` both appear in the top 5, validating the feature engineering step.
4. **Service add-ons matter** — customers with no `OnlineSecurity` or `TechSupport` are more likely to churn, suggesting these add-ons build loyalty.

\---

## Web Interface \& API

### Web Form

Navigate to `http://localhost:5000` to use the prediction form. Fill in 19 customer fields across three sections (Profile, Account, Services) and click **Predict Churn Risk**.

### Result Page

Shows:

* Churn probability (animated ring chart)
* Risk tier: **Low / Medium / High / Critical**
* Retention action recommendations
* Customer data summary
* Model metadata

\---

## Deployment Guide

### Local Development

```bash
python -m flask --app src.web\_app run --debug --port 5000
```

### Production (Gunicorn)

```bash
gunicorn "src.web\_app:create\_app()" --workers 2 --bind 0.0.0.0:5000
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir
COPY . .
RUN python scripts/train\_pipeline.py
CMD \["gunicorn", "src.web\_app:create\_app()", "--bind", "0.0.0.0:5000"]
```

### Retraining

```bash
# Retrain on new data (place CSV in data/raw/customer\_data.csv)
python scripts/train\_pipeline.py
# Restart the server to load the new model
```

\---

## API Documentation

### Base URL

```
http://localhost:5000
```

### Endpoints

#### `GET /health`

Health check for load balancers.

```json
{ "status": "healthy" }
```

#### `GET /api/model/info`

Returns metadata about the active model.

```json
{
  "status": "ready",
  "model\_name": "Random Forest",
  "trained\_at": "2026-03-27T...",
  "feature\_count": 52
}
```

#### `POST /api/predict`

Single customer prediction.

**Request:**

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 3,
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 256.5,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes"
}
```

**Response:**

```json
{
  "status": "success",
  "result": {
    "prediction": "Churn",
    "will\_churn": true,
    "churn\_probability": 0.7823,
    "stay\_probability": 0.2177,
    "risk\_tier": "High",
    "risk\_icon": "🔴",
    "risk\_message": "Customer is at significant churn risk.",
    "retention\_actions": \[
      "Immediate retention specialist contact",
      "Offer 2-year contract incentive",
      "Free tech support upgrade"
    ],
    "threshold\_used": 0.5
  }
}
```

**Error codes:**

* `400` — Invalid or missing JSON body
* `422` — Input validation failed (bad field values)
* `503` — Model not loaded

#### `POST /api/predict/batch`

Batch predictions (up to 1,000 records).

**Request:**

```json
{ "customers": \[ {...}, {...} ] }
```

**Response:**

```json
{
  "status": "success",
  "total": 2,
  "succeeded": 2,
  "failed": 0,
  "predictions": \[ {...}, {...} ],
  "errors": \[]
}
```

**Field validation rules:**

|Field|Valid values|
|-|-|
|gender|"Male", "Female"|
|SeniorCitizen|0, 1|
|Partner, Dependents, PhoneService, PaperlessBilling|"Yes", "No"|
|Contract|"Month-to-month", "One year", "Two year"|
|InternetService|"DSL", "Fiber optic", "No"|
|tenure|Integer ≥ 0|
|MonthlyCharges, TotalCharges|Float ≥ 0|

\---

## Testing

```bash
# Run all 56 tests
python -m pytest tests/ -v

# Run with coverage report
python -m pytest tests/ --cov=src --cov-report=term-missing

# Run only unit tests (fast, no model required)
python -m pytest tests/test\_preprocessing.py tests/test\_model.py -v

# Run API tests (requires trained model)
python -m pytest tests/test\_api.py -v
```

**Test coverage by module:**

|Test File|Tests|Coverage Area|
|-|-|-|
|test\_preprocessing.py|18|DataLoader, FeatureEngineer, ChurnPreprocessor, DataSplitter|
|test\_model.py|22|ModelEvaluator, FeatureImportance, ModelRegistry, CustomerInput, PredictionResult|
|test\_api.py|16|All Flask routes, validation, error codes, business logic|
|**Total**|**56**|Full pipeline|

\---

## Analysis Questions Answered

**Q: Which features have the strongest predictive power?**  
A: Contract type (M2M vs 2-year) accounts for \~50% of the model's importance. Engineered feature `ContractScore` is the second most important, validating the feature engineering step. Financial features (AvgMonthlyCharge, TotalCharges) form the next tier.

**Q: How does model performance vary across algorithms?**  
A: All four models achieved 0.83–0.84 ROC-AUC, suggesting the problem is not too complex for any of them. The main difference is in the precision-recall tradeoff: Gradient Boosting had the highest precision (65%) but lowest recall (57%); Logistic Regression and XGBoost had the highest recall (80%) but lower precision (\~58%).

**Q: What is the trade-off between complexity and accuracy?**  
A: Logistic Regression (simplest) achieved 0.8312 AUC vs. Random Forest's 0.8392 — a difference of <1%. For this dataset, model complexity provides diminishing returns. LR would be preferred in regulated environments where model explainability is required.

**Q: How does feature engineering improve performance?**  
A: The engineered `ContractScore` became the #2 most important feature globally, ahead of all raw numerical features. `AvgMonthlyCharge` (derived) ranked #4, above raw `MonthlyCharges` (ranked #7). This confirms that domain-driven features add signal beyond what raw features provide.

**Q: What are the business implications?**  
A: The model suggests the retention team should focus on: (1) converting M2M customers to 1- or 2-year contracts, (2) reaching out to customers in their first 6 months, (3) upselling `OnlineSecurity` and `TechSupport` as loyalty-building add-ons, and (4) investigating the high `ElectronicCheck` churn rate (possibly a payment friction issue).

\---

## Troubleshooting Guide

|Issue|Cause|Fix|
|-|-|-|
|`FileNotFoundError: best\_model.pkl`|Model not trained|Run `python scripts/train\_pipeline.py`|
|`ModuleNotFoundError: src`|Wrong working directory|Run commands from project root|
|`422 Unprocessable Entity`|Invalid field value|Check field validation rules in API docs|
|`503 Service Unavailable`|Model not loaded at startup|Check server logs; retrain if needed|
|`RuntimeError: Call fit\_transform() first`|Using preprocessor before fitting|Always call `run\_preprocessing()` first|
|High false positive rate|Threshold too low|Adjust `classification\_threshold` in config.yaml|
|Poor recall on minority class|Class imbalance not handled|Verify `class\_weight` / `scale\_pos\_weight` in config|
|Slow prediction|First request cold-loads model|Subsequent requests are fast (model cached in memory)|



\---



\## Screenshots



\### Prediction Form

!\[Home Page](docs/screenshots/01\_home\_page.png)



\### Filled Form

!\[Prediction Form](docs/screenshots/02\_prediction\_form.png)



\### Critical Risk Result (86.3% churn)

!\[Critical Result](docs/screenshots/03\_critical\_result.png)



\### Low Risk Result

!\[Low Risk Result](docs/screenshots/04\_low\_risk\_result.png)



\### Training Pipeline Output

!\[Training Output](docs/screenshots/05\_training\_output.png)



\### Test Suite — 56/56 Passing

!\[Tests Passing](docs/screenshots/06\_tests\_passing.png)

