"""
tests/test_preprocessing.py
============================
Unit tests for data loading, validation, feature engineering, and preprocessing.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data_preprocessing import (
    DataLoader,
    FeatureEngineer,
    ChurnPreprocessor,
    DataSplitter,
    load_config,
)

CONFIG_PATH = "config/config.yaml"


@pytest.fixture
def cfg():
    return load_config(CONFIG_PATH)


@pytest.fixture
def sample_df():
    """Minimal synthetic DataFrame mimicking raw customer data."""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "customerID":        [f"C{i:04d}" for i in range(n)],
        "gender":            np.random.choice(["Male", "Female"], n),
        "SeniorCitizen":     np.random.choice([0, 1], n),
        "Partner":           np.random.choice(["Yes", "No"], n),
        "Dependents":        np.random.choice(["Yes", "No"], n),
        "tenure":            np.random.randint(1, 72, n),
        "PhoneService":      np.random.choice(["Yes", "No"], n),
        "MultipleLines":     np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService":   np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity":    np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup":      np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection":  np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport":       np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV":       np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies":   np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract":          np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling":  np.random.choice(["Yes", "No"], n),
        "PaymentMethod":     np.random.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges":    np.random.uniform(18, 120, n).round(2),
        "TotalCharges":      np.random.uniform(18, 8000, n).round(2),
        "Churn":             np.random.choice([0, 1], n, p=[0.74, 0.26]),
    })
    return df


# ── DataLoader tests ─────────────────────────────────────

class TestDataLoader:
    def test_validate_returns_dataframe(self, cfg, sample_df):
        loader = DataLoader(cfg)
        result = loader.validate(sample_df)
        assert isinstance(result, pd.DataFrame)

    def test_validate_target_binary(self, cfg, sample_df):
        loader = DataLoader(cfg)
        result = loader.validate(sample_df)
        assert set(result["Churn"].unique()).issubset({0, 1})

    def test_validate_string_target(self, cfg, sample_df):
        """Yes/No string target should be converted to 0/1."""
        sample_df["Churn"] = sample_df["Churn"].map({0: "No", 1: "Yes"})
        loader = DataLoader(cfg)
        result = loader.validate(sample_df)
        # Values must be 0 or 1 regardless of dtype (handles pandas 2.x StringDtype)
        unique_vals = set(result["Churn"].unique())
        assert unique_vals.issubset({0, 1}), f"Expected {{0,1}}, got {unique_vals}"

    def test_validate_fixes_total_charges_nan(self, cfg, sample_df):
        sample_df.loc[0, "TotalCharges"] = np.nan
        loader = DataLoader(cfg)
        result = loader.validate(sample_df)
        assert result["TotalCharges"].isna().sum() == 0

    def test_validate_raises_on_missing_column(self, cfg, sample_df):
        with pytest.raises(ValueError, match="Missing required columns"):
            loader = DataLoader(cfg)
            loader.validate(sample_df.drop(columns=["tenure"]))


# ── FeatureEngineer tests ────────────────────────────────

class TestFeatureEngineer:
    def test_fit_transform_adds_new_columns(self, cfg, sample_df):
        fe = FeatureEngineer(cfg)
        out = fe.fit_transform(sample_df)
        new_cols = ["NumServices", "AvgMonthlyCharge",
                    "ChargesPerService", "TenureGroup",
                    "HasMultiServices", "HighValueCustomer", "ContractScore"]
        for col in new_cols:
            assert col in out.columns, f"Missing: {col}"

    def test_num_services_range(self, cfg, sample_df):
        fe = FeatureEngineer(cfg)
        out = fe.fit_transform(sample_df)
        assert out["NumServices"].between(0, 9).all()

    def test_tenure_group_categories(self, cfg, sample_df):
        fe = FeatureEngineer(cfg)
        out = fe.fit_transform(sample_df)
        assert out["TenureGroup"].between(0, 4).all()

    def test_contract_score_values(self, cfg, sample_df):
        fe = FeatureEngineer(cfg)
        out = fe.fit_transform(sample_df)
        assert set(out["ContractScore"].unique()).issubset({0, 1, 2})

    def test_transform_without_fit_fails(self, cfg, sample_df):
        """FeatureEngineer.transform without fit should still work
        (charges_75th falls back to 70 if None)."""
        fe = FeatureEngineer(cfg)
        out = fe.transform(sample_df)
        assert "NumServices" in out.columns


# ── ChurnPreprocessor tests ──────────────────────────────

class TestChurnPreprocessor:
    def test_fit_transform_shape(self, cfg, sample_df):
        prep = ChurnPreprocessor(cfg)
        X, y = prep.fit_transform(sample_df)
        assert X.ndim == 2
        assert len(y) == len(sample_df)
        assert X.shape[0] == len(sample_df)

    def test_feature_names_set(self, cfg, sample_df):
        prep = ChurnPreprocessor(cfg)
        prep.fit_transform(sample_df)
        assert prep.feature_names_ is not None
        assert len(prep.feature_names_) == prep.preprocessor_.transform(
            prep.feature_eng.transform(sample_df).drop(
                columns=["Churn", "customerID"], errors="ignore"
            )
        ).shape[1]

    def test_transform_inference(self, cfg, sample_df):
        """transform() without target column should not raise."""
        prep = ChurnPreprocessor(cfg)
        prep.fit_transform(sample_df)
        df_inf = sample_df.drop(columns=["Churn"])
        X_inf = prep.transform(df_inf)
        assert X_inf.shape[0] == len(df_inf)

    def test_no_nan_in_output(self, cfg, sample_df):
        prep = ChurnPreprocessor(cfg)
        X, y = prep.fit_transform(sample_df)
        assert not np.isnan(X).any(), "NaN values found in preprocessed output"

    def test_save_and_load(self, cfg, sample_df, tmp_path):
        prep = ChurnPreprocessor(cfg)
        X, y = prep.fit_transform(sample_df)
        save_path = str(tmp_path / "test_preprocessor.pkl")
        prep.save(save_path)
        loaded = ChurnPreprocessor.load(save_path)
        X2, _ = loaded.fit_transform(sample_df)
        # Shapes must match
        assert X.shape == X2.shape


# ── DataSplitter tests ───────────────────────────────────

class TestDataSplitter:
    def test_split_sizes(self, cfg):
        splitter = DataSplitter(cfg)
        n = 500
        X = np.random.rand(n, 10)
        y = np.random.choice([0, 1], n)
        X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X, y)
        total = len(y_train) + len(y_val) + len(y_test)
        assert total == n

    def test_split_stratification(self, cfg):
        """Churn rate in each split should be roughly similar."""
        splitter = DataSplitter(cfg)
        n = 1000
        X = np.random.rand(n, 5)
        y = np.random.choice([0, 1], n, p=[0.74, 0.26])
        _, _, _, y_train, y_val, y_test = splitter.split(X, y)
        for split_y in [y_train, y_val, y_test]:
            assert abs(split_y.mean() - y.mean()) < 0.08
