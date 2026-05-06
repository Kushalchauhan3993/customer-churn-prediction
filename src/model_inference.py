"""
src/model_inference.py
======================
Production-ready inference module for the Customer Churn Prediction system.

Responsibilities
----------------
* Load trained model + preprocessor from disk
* Validate & sanitise raw input (single record or batch)
* Return prediction + probability + risk tier + explanation
* Comprehensive error handling & input validation
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# Input Schema (Pydantic v2)
# ─────────────────────────────────────────────────────────

class CustomerInput(BaseModel):
    """Validated schema for a single customer record."""

    # Demographics
    gender:         str   = Field(..., description="Male / Female")
    SeniorCitizen:  int   = Field(..., ge=0, le=1)
    Partner:        str   = Field(..., description="Yes / No")
    Dependents:     str   = Field(..., description="Yes / No")

    # Account info
    tenure:         int   = Field(..., ge=0, le=100)
    Contract:       str   = Field(..., description="Month-to-month / One year / Two year")
    PaperlessBilling: str = Field(..., description="Yes / No")
    PaymentMethod:  str

    # Charges
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges:   float = Field(..., ge=0)

    # Phone service
    PhoneService:   str   = Field(..., description="Yes / No")
    MultipleLines:  str

    # Internet service
    InternetService:  str
    OnlineSecurity:   str
    OnlineBackup:     str
    DeviceProtection: str
    TechSupport:      str
    StreamingTV:      str
    StreamingMovies:  str

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        valid = {"Male", "Female"}
        if v not in valid:
            raise ValueError(f"gender must be one of {valid}")
        return v

    @field_validator("Contract")
    @classmethod
    def validate_contract(cls, v):
        valid = {"Month-to-month", "One year", "Two year"}
        if v not in valid:
            raise ValueError(f"Contract must be one of {valid}")
        return v

    @field_validator("InternetService")
    @classmethod
    def validate_internet(cls, v):
        valid = {"DSL", "Fiber optic", "No"}
        if v not in valid:
            raise ValueError(f"InternetService must be one of {valid}")
        return v

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to single-row DataFrame for the preprocessor."""
        return pd.DataFrame([self.model_dump()])


# ─────────────────────────────────────────────────────────
# Prediction Result
# ─────────────────────────────────────────────────────────

class PredictionResult:
    """Holds one inference result with full interpretation."""

    RISK_TIERS = {
        (0.00, 0.30): ("Low",    "🟢", "Customer is likely to stay."),
        (0.30, 0.55): ("Medium", "🟡", "Customer shows some churn signals."),
        (0.55, 0.75): ("High",   "🔴", "Customer is at significant churn risk."),
        (0.75, 1.01): ("Critical","🚨", "Customer is very likely to churn."),
    }

    RETENTION_ACTIONS = {
        "Low":      ["Continue regular engagement", "Offer loyalty rewards"],
        "Medium":   ["Personal outreach call", "Offer plan upgrade", "Discount on renewal"],
        "High":     ["Immediate retention specialist contact",
                     "Offer 2-year contract incentive", "Free tech support upgrade"],
        "Critical": ["Emergency retention intervention",
                     "Offer significant discount or free month",
                     "Escalate to retention manager"],
    }

    def __init__(
        self,
        churn_probability: float,
        threshold: float = 0.5,
        feature_contrib: Optional[Dict[str, float]] = None,
    ):
        self.churn_probability  = round(float(churn_probability), 4)
        self.stay_probability   = round(1.0 - self.churn_probability, 4)
        self.will_churn         = self.churn_probability >= threshold
        self.threshold          = threshold
        self.feature_contrib    = feature_contrib or {}

        # Risk tier
        for (lo, hi), (tier, icon, msg) in self.RISK_TIERS.items():
            if lo <= self.churn_probability < hi:
                self.risk_tier = tier
                self.risk_icon = icon
                self.risk_msg  = msg
                break

        self.retention_actions = self.RETENTION_ACTIONS.get(self.risk_tier, [])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction":          "Churn" if self.will_churn else "Retain",
            "will_churn":          self.will_churn,
            "churn_probability":   self.churn_probability,
            "stay_probability":    self.stay_probability,
            "risk_tier":           self.risk_tier,
            "risk_icon":           self.risk_icon,
            "risk_message":        self.risk_msg,
            "retention_actions":   self.retention_actions,
            "threshold_used":      self.threshold,
        }

    def __repr__(self) -> str:
        return (
            f"PredictionResult(churn_prob={self.churn_probability:.2%}, "
            f"tier={self.risk_tier}, will_churn={self.will_churn})"
        )


# ─────────────────────────────────────────────────────────
# Inference Engine
# ─────────────────────────────────────────────────────────

class ChurnInferenceEngine:
    """
    Loads model + preprocessor and serves predictions.

    Parameters
    ----------
    config_path : str
        Path to config/config.yaml
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.threshold   = self.config["evaluation"]["classification_threshold"]
        self._model      = None
        self._preprocessor = None
        self._metadata   = None

    # ── Loading ──────────────────────────────────────────

    def load(self) -> "ChurnInferenceEngine":
        """Load model + preprocessor from disk."""
        import joblib

        reg   = self.config["model_registry"]
        m_dir = Path(reg["models_dir"])

        model_path = m_dir / reg["best_model_name"]
        prep_path  = m_dir / reg["preprocessor_name"]
        meta_path  = m_dir / reg["metadata_name"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {model_path}. "
                "Run the training pipeline first."
            )

        self._model        = joblib.load(model_path)
        self._preprocessor = joblib.load(prep_path)
        self._metadata     = json.load(open(meta_path)) if meta_path.exists() else {}

        log.info("Inference engine ready. Model: %s",
                 self._metadata.get("best_model", "unknown"))
        return self

    def _check_loaded(self):
        if self._model is None:
            raise RuntimeError("Call .load() before making predictions.")

    # ── Single prediction ────────────────────────────────

    def predict(
        self,
        customer: Union[CustomerInput, Dict[str, Any]],
    ) -> PredictionResult:
        """Predict churn for a single customer."""
        self._check_loaded()

        if isinstance(customer, dict):
            customer = CustomerInput(**customer)

        df     = customer.to_dataframe()
        X_proc = self._preprocessor.transform(df)
        prob   = self._model.predict_proba(X_proc)[0, 1]

        result = PredictionResult(prob, threshold=self.threshold)
        log.info("Prediction: %s (prob=%.4f, tier=%s)",
                 result.prediction if hasattr(result, "prediction") else "?",
                 prob, result.risk_tier)
        return result

    # ── Batch prediction ─────────────────────────────────

    def predict_batch(
        self,
        customers: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Predict churn for a list of customers."""
        self._check_loaded()
        results = []
        errors  = []

        for i, raw in enumerate(customers):
            try:
                c = CustomerInput(**raw)
                r = self.predict(c)
                results.append({"index": i, **r.to_dict()})
            except Exception as e:
                errors.append({"index": i, "error": str(e)})

        if errors:
            log.warning("%d records failed validation: %s", len(errors), errors[:3])

        return results, errors

    # ── Metadata ─────────────────────────────────────────

    def model_info(self) -> Dict[str, Any]:
        self._check_loaded()
        return {
            "model_name":    self._metadata.get("best_model", "Unknown"),
            "trained_at":    self._metadata.get("trained_at", "Unknown"),
            "feature_count": self._metadata.get("feature_count", 0),
        }


# ─────────────────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────────────────

SAMPLE_CUSTOMER = {
    "gender":           "Female",
    "SeniorCitizen":    0,
    "Partner":          "Yes",
    "Dependents":       "No",
    "tenure":           3,
    "Contract":         "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod":    "Electronic check",
    "MonthlyCharges":   85.5,
    "TotalCharges":     256.5,
    "PhoneService":     "Yes",
    "MultipleLines":    "No",
    "InternetService":  "Fiber optic",
    "OnlineSecurity":   "No",
    "OnlineBackup":     "No",
    "DeviceProtection": "No",
    "TechSupport":      "No",
    "StreamingTV":      "Yes",
    "StreamingMovies":  "Yes",
}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    engine = ChurnInferenceEngine().load()
    result = engine.predict(SAMPLE_CUSTOMER)
    print(json.dumps(result.to_dict(), indent=2))
