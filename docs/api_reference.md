\# API Reference — ChurnGuard AI



\## Base URL





\## Endpoints



\### GET /health

Health check endpoint.



\*\*Response:\*\*

```json

{"status": "healthy"}

```



\---



\### GET /api/model/info

Returns metadata about the loaded model.



\*\*Response:\*\*

```json

{

&#x20; "status": "ready",

&#x20; "model\_name": "Random Forest",

&#x20; "trained\_at": "2026-05-06T23:49:37",

&#x20; "feature\_count": 52

}

```



\---



\### POST /api/predict

Single customer churn prediction.



\*\*Request body:\*\*

```json

{

&#x20; "gender": "Female",

&#x20; "SeniorCitizen": 0,

&#x20; "Partner": "Yes",

&#x20; "Dependents": "No",

&#x20; "tenure": 3,

&#x20; "Contract": "Month-to-month",

&#x20; "PaperlessBilling": "Yes",

&#x20; "PaymentMethod": "Electronic check",

&#x20; "MonthlyCharges": 85.5,

&#x20; "TotalCharges": 256.5,

&#x20; "PhoneService": "Yes",

&#x20; "MultipleLines": "No",

&#x20; "InternetService": "Fiber optic",

&#x20; "OnlineSecurity": "No",

&#x20; "OnlineBackup": "No",

&#x20; "DeviceProtection": "No",

&#x20; "TechSupport": "No",

&#x20; "StreamingTV": "Yes",

&#x20; "StreamingMovies": "Yes"

}

```



\*\*Response:\*\*

```json

{

&#x20; "status": "success",

&#x20; "result": {

&#x20;   "prediction": "Churn",

&#x20;   "will\_churn": true,

&#x20;   "churn\_probability": 0.8302,

&#x20;   "stay\_probability": 0.1698,

&#x20;   "risk\_tier": "Critical",

&#x20;   "risk\_message": "Customer is very likely to churn.",

&#x20;   "retention\_actions": \[

&#x20;     "Emergency retention intervention",

&#x20;     "Offer significant discount or free month",

&#x20;     "Escalate to retention manager"

&#x20;   ],

&#x20;   "threshold\_used": 0.5

&#x20; }

}

```



\*\*Error codes:\*\*

| Code | Meaning |

|---|---|

| 400 | Invalid or missing JSON body |

| 422 | Field validation failed |

| 503 | Model not loaded |



\---



\### POST /api/predict/batch

Batch predictions for up to 1,000 customers.



\*\*Request body:\*\*

```json

{

&#x20; "customers": \[ {...}, {...} ]

}

```



\*\*Response:\*\*

```json

{

&#x20; "status": "success",

&#x20; "total": 2,

&#x20; "succeeded": 2,

&#x20; "failed": 0,

&#x20; "predictions": \[ {...}, {...} ],

&#x20; "errors": \[]

}

```



\## Field Validation Rules



| Field | Valid Values |

|---|---|

| gender | "Male", "Female" |

| SeniorCitizen | 0, 1 |

| Contract | "Month-to-month", "One year", "Two year" |

| InternetService | "DSL", "Fiber optic", "No" |

| tenure | Integer ≥ 0 |

| MonthlyCharges | Float ≥ 0 |

| TotalCharges | Float ≥ 0 |

