"""
tests/test_model.py
====================
Tests for model training, evaluation, and inference engine.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import yaml

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.model_training import (
    ModelEvaluator,
    FeatureImportanceAnalyzer,
    ModelRegistry,
    ChurnModelTrainer,
    build_models,
)
from src.model_inference import CustomerInput, PredictionResult


CONFIG_PATH = "config/config.yaml"


@pytest.fixture
def cfg():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


@pytest.fixture
def imbalanced_data():
    """Synthetic binary classification dataset (imbalanced ~74/26)."""
    X, y = make_classification(
        n_samples=600, n_features=20, n_informative=10,
        n_redundant=3, weights=[0.74, 0.26], random_state=42
    )
    mid = int(len(X) * 0.7)
    return X[:mid], X[mid:], y[:mid], y[mid:]


@pytest.fixture
def fitted_lr():
    X, y = make_classification(n_samples=300, random_state=42)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X, y)
    return model, X, y


# ── ModelEvaluator tests ─────────────────────────────────

class TestModelEvaluator:
    def test_evaluate_returns_all_metrics(self, fitted_lr):
        model, X, y = fitted_lr
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X, y)
        required = ["accuracy", "precision", "recall", "f1_score",
                    "roc_auc", "pr_auc", "confusion_matrix"]
        for key in required:
            assert key in metrics, f"Missing metric: {key}"

    def test_accuracy_in_range(self, fitted_lr):
        model, X, y = fitted_lr
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X, y)
        assert 0 <= metrics["accuracy"] <= 1

    def test_roc_auc_above_random(self, fitted_lr):
        model, X, y = fitted_lr
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X, y)
        # On training data, AUC should be comfortably above 0.5
        assert metrics["roc_auc"] > 0.55

    def test_confusion_matrix_shape(self, fitted_lr):
        model, X, y = fitted_lr
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X, y)
        cm = metrics["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2

    def test_cross_validate(self, fitted_lr):
        model, X, y = fitted_lr
        evaluator = ModelEvaluator()
        cv_res = evaluator.cross_validate_model(model, X, y, cv=3)
        assert "cv_roc_auc_mean" in cv_res
        assert 0 <= cv_res["cv_roc_auc_mean"] <= 1


# ── FeatureImportanceAnalyzer tests ─────────────────────

class TestFeatureImportanceAnalyzer:
    def test_tree_importances(self):
        X, y = make_classification(n_samples=200, n_features=10, random_state=0)
        rf = RandomForestClassifier(n_estimators=20, random_state=0)
        rf.fit(X, y)
        names = [f"feature_{i}" for i in range(10)]
        fi = FeatureImportanceAnalyzer()
        df = fi.get_importances(rf, names, top_n=10)
        assert len(df) == 10
        assert "feature" in df.columns and "importance" in df.columns

    def test_lr_importances(self):
        X, y = make_classification(n_samples=200, n_features=8, random_state=0)
        lr = LogisticRegression(max_iter=500, random_state=0)
        lr.fit(X, y)
        names = [f"f_{i}" for i in range(8)]
        fi = FeatureImportanceAnalyzer()
        df = fi.get_importances(lr, names)
        assert df["importance"].gt(0).any()

    def test_importance_ranks_descending(self):
        X, y = make_classification(n_samples=300, n_features=15, random_state=7)
        rf = RandomForestClassifier(n_estimators=30, random_state=7)
        rf.fit(X, y)
        names = [f"col_{i}" for i in range(15)]
        fi = FeatureImportanceAnalyzer()
        df = fi.get_importances(rf, names)
        assert df["importance"].is_monotonic_decreasing


# ── ModelRegistry tests ──────────────────────────────────

class TestModelRegistry:
    def test_save_and_load(self, cfg, tmp_path):
        cfg_copy = dict(cfg)
        cfg_copy["model_registry"] = dict(cfg["model_registry"])
        cfg_copy["model_registry"]["models_dir"] = str(tmp_path / "models")

        registry = ModelRegistry(cfg_copy)
        X, y = make_classification(n_samples=100, random_state=0)
        model = LogisticRegression(max_iter=200).fit(X, y)
        metrics = {"roc_auc": 0.85, "f1_score": 0.78}

        registry.save_model(model, "Test Model", metrics, is_best=True)

        best = registry.load_best_model()
        assert hasattr(best, "predict_proba")

    def test_save_metadata(self, cfg, tmp_path):
        cfg_copy = dict(cfg)
        cfg_copy["model_registry"] = dict(cfg["model_registry"])
        cfg_copy["model_registry"]["models_dir"] = str(tmp_path / "models")

        registry = ModelRegistry(cfg_copy)
        results = {"LR": {"roc_auc": 0.8, "f1_score": 0.7}}
        registry.save_metadata(results, "LR", ["feat1", "feat2"])

        meta = registry.load_metadata()
        assert meta["best_model"] == "LR"


# ── CustomerInput validation tests ───────────────────────

class TestCustomerInput:
    VALID_INPUT = {
        "gender":           "Female",
        "SeniorCitizen":    0,
        "Partner":          "Yes",
        "Dependents":       "No",
        "tenure":           12,
        "Contract":         "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod":    "Electronic check",
        "MonthlyCharges":   65.0,
        "TotalCharges":     780.0,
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

    def test_valid_input(self):
        customer = CustomerInput(**self.VALID_INPUT)
        assert customer.tenure == 12

    def test_to_dataframe(self):
        customer = CustomerInput(**self.VALID_INPUT)
        df = customer.to_dataframe()
        assert df.shape == (1, len(self.VALID_INPUT))

    def test_invalid_gender_raises(self):
        bad = dict(self.VALID_INPUT)
        bad["gender"] = "Unknown"
        with pytest.raises(Exception):
            CustomerInput(**bad)

    def test_invalid_contract_raises(self):
        bad = dict(self.VALID_INPUT)
        bad["Contract"] = "Weekly"
        with pytest.raises(Exception):
            CustomerInput(**bad)

    def test_invalid_internet_raises(self):
        bad = dict(self.VALID_INPUT)
        bad["InternetService"] = "Satellite"
        with pytest.raises(Exception):
            CustomerInput(**bad)

    def test_negative_tenure_raises(self):
        bad = dict(self.VALID_INPUT)
        bad["tenure"] = -5
        with pytest.raises(Exception):
            CustomerInput(**bad)


# ── PredictionResult tests ───────────────────────────────

class TestPredictionResult:
    def test_low_risk(self):
        r = PredictionResult(0.10)
        assert r.risk_tier == "Low"
        assert not r.will_churn

    def test_medium_risk(self):
        r = PredictionResult(0.45)
        assert r.risk_tier == "Medium"

    def test_high_risk(self):
        r = PredictionResult(0.65)
        assert r.risk_tier == "High"
        assert r.will_churn

    def test_critical_risk(self):
        r = PredictionResult(0.85)
        assert r.risk_tier == "Critical"
        assert r.will_churn

    def test_to_dict_keys(self):
        r = PredictionResult(0.72)
        d = r.to_dict()
        for key in ["prediction", "will_churn", "churn_probability",
                    "stay_probability", "risk_tier", "retention_actions"]:
            assert key in d

    def test_probabilities_sum_to_one(self):
        r = PredictionResult(0.37)
        assert abs(r.churn_probability + r.stay_probability - 1.0) < 1e-6

    def test_retention_actions_not_empty_for_high_risk(self):
        r = PredictionResult(0.80)
        assert len(r.retention_actions) > 0
