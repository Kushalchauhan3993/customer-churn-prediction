"""
src/data_preprocessing.py
==========================
Complete data preprocessing pipeline for Customer Churn Prediction.

Responsibilities
----------------
* Load and validate raw CSV data
* Exploratory data analysis helpers
* Feature engineering (derived features, interaction terms)
* Categorical encoding (OneHot + Label)
* Numerical scaling (StandardScaler / RobustScaler)
* Handle class imbalance via SMOTE
* Train/validation/test split with stratification
* Fit & transform (sklearn Pipeline-compatible)
* Persist and reload the fitted preprocessor
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Tuple, Dict, Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# Configuration loader
# ─────────────────────────────────────────────────────────

def load_config(path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────
# DataLoader
# ─────────────────────────────────────────────────────────

class DataLoader:
    """Load and perform sanity checks on raw customer data."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.raw_path = config["data"]["raw_path"]
        self.target   = config["data"]["target_column"]

    def load(self) -> pd.DataFrame:
        log.info("Loading data from: %s", self.raw_path)
        df = pd.read_csv(self.raw_path)
        log.info("Loaded %d rows × %d columns", *df.shape)
        return df

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic schema validation — raise if critical columns are missing."""
        required = [self.target, "customerID", "tenure",
                    "MonthlyCharges", "TotalCharges"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Fix TotalCharges — sometimes loaded as string with spaces
        if df["TotalCharges"].dtype == object:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Impute missing TotalCharges with tenure × MonthlyCharges
        mask = df["TotalCharges"].isna()
        df.loc[mask, "TotalCharges"] = (
            df.loc[mask, "tenure"] * df.loc[mask, "MonthlyCharges"]
        )

        # Encode target if still "Yes"/"No" string
        if df[self.target].dtype == object or hasattr(df[self.target].dtype, "na_value") or str(df[self.target].dtype) == "str":
            df[self.target] = (df[self.target] == "Yes").astype(int)

        log.info("Validation passed. Missing values: %d",
                 df.isnull().sum().sum())
        return df

    def summary(self, df: pd.DataFrame) -> None:
        """Print concise EDA summary."""
        print("\n" + "═" * 60)
        print("  DATASET SUMMARY")
        print("═" * 60)
        print(f"  Shape          : {df.shape}")
        print(f"  Churn rate     : {df[self.target].mean():.2%}")
        print(f"  Numeric cols   : {df.select_dtypes(include=np.number).shape[1]}")
        print(f"  Categorical col: {df.select_dtypes(include=object).shape[1]}")
        print(f"  Duplicates     : {df.duplicated().sum()}")
        print("═" * 60 + "\n")


# ─────────────────────────────────────────────────────────
# Feature Engineer
# ─────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Domain-driven feature engineering for telecom churn.

    New features created
    --------------------
    NumServices         — total add-on services subscribed
    AvgMonthlyCharge    — TotalCharges / tenure (per-month average)
    ChargesPerService   — MonthlyCharges / max(NumServices, 1)
    TenureGroup         — ordinal bucket (0 = new, 4 = loyal)
    HasMultiServices    — binary: ≥3 services
    HighValueCustomer   — binary: MonthlyCharges > 75th-percentile
    ContractScore       — numeric encoding for contract stability
    """

    SERVICE_COLS = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._charges_75th: float | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        self._charges_75th = df["MonthlyCharges"].quantile(0.75)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Number of active services
        service_active = df[self.SERVICE_COLS].isin(["Yes", "DSL",
                                                      "Fiber optic"]).sum(axis=1)
        df["NumServices"] = service_active

        # Average monthly charge over lifetime
        df["AvgMonthlyCharge"] = (
            df["TotalCharges"] / df["tenure"].replace(0, 1)
        ).round(2)

        # Charge per service unit
        df["ChargesPerService"] = (
            df["MonthlyCharges"] / df["NumServices"].replace(0, 1)
        ).round(2)

        # Tenure group (ordinal 0–4)
        df["TenureGroup"] = pd.cut(
            df["tenure"],
            bins=[0, 6, 12, 24, 48, 999],
            labels=[0, 1, 2, 3, 4],
            include_lowest=True,
        ).astype(int)

        # Binary flags
        df["HasMultiServices"]   = (df["NumServices"] >= 3).astype(int)
        df["HighValueCustomer"]  = (
            df["MonthlyCharges"] > (self._charges_75th or 70)
        ).astype(int)

        # Contract stability score
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        df["ContractScore"] = df["Contract"].map(contract_map).fillna(0)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ─────────────────────────────────────────────────────────
# Preprocessing Pipeline
# ─────────────────────────────────────────────────────────

class ChurnPreprocessor:
    """
    sklearn-compatible preprocessing pipeline.

    Steps
    -----
    1. Feature engineering (custom transformer)
    2. Drop irrelevant columns
    3. Separate numerical and categorical columns
    4. Numerical: median imputation → RobustScaler
    5. Categorical: constant imputation → OneHotEncoder
    6. ColumnTransformer to assemble features
    """

    def __init__(self, config: Dict[str, Any]):
        self.config         = config
        self.target         = config["data"]["target_column"]
        self.drop_cols      = config["features"]["drop_columns"]
        self.feature_eng    = FeatureEngineer(config)
        self.preprocessor_  = None          # fitted ColumnTransformer
        self.feature_names_ = None          # output column names
        self.label_encoder_ = LabelEncoder()
        self.is_fitted_     = False

    # ── private helpers ──────────────────────────────────

    def _split_features(self, df: pd.DataFrame):
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=object).columns.tolist()
        return num_cols, cat_cols

    def _build_pipeline(
        self, num_cols: list, cat_cols: list
    ) -> ColumnTransformer:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  RobustScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant",
                                      fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=False)),
        ])
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, num_cols),
                ("cat", categorical_pipeline, cat_cols),
            ],
            remainder="drop",
        )

    def _get_feature_names(
        self, num_cols: list, cat_cols: list
    ) -> list[str]:
        cat_encoder = (
            self.preprocessor_
            .named_transformers_["cat"]
            .named_steps["encoder"]
        )
        cat_names = cat_encoder.get_feature_names_out(cat_cols).tolist()
        return num_cols + cat_names

    # ── public API ───────────────────────────────────────

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        log.info("Fitting preprocessor …")

        # Feature engineering
        df = self.feature_eng.fit_transform(df)

        # Separate target & drop IDs
        y  = df[self.target].values
        X  = df.drop(columns=[self.target] + self.drop_cols, errors="ignore")

        # Build & fit column transformer
        num_cols, cat_cols = self._split_features(X)
        self.preprocessor_ = self._build_pipeline(num_cols, cat_cols)
        X_proc = self.preprocessor_.fit_transform(X)
        self.feature_names_ = self._get_feature_names(num_cols, cat_cols)
        self.is_fitted_     = True

        log.info("Preprocessor fitted. Output shape: %s", X_proc.shape)
        log.info("Features: %d numerical | %d categorical",
                 len(num_cols), len(cat_cols))
        return X_proc, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Call fit_transform() first.")

        df = self.feature_eng.transform(df)

        # Handle target column if present (inference without labels)
        cols_to_drop = [self.target] + self.drop_cols
        X = df.drop(columns=[c for c in cols_to_drop if c in df.columns],
                    errors="ignore")
        return self.preprocessor_.transform(X)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        log.info("Preprocessor saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "ChurnPreprocessor":
        obj = joblib.load(path)
        log.info("Preprocessor loaded ← %s", path)
        return obj


# ─────────────────────────────────────────────────────────
# Data Splitter
# ─────────────────────────────────────────────────────────

class DataSplitter:
    """Stratified train / validation / test split."""

    def __init__(self, config: Dict[str, Any]):
        self.test_size  = config["data"]["test_size"]
        self.val_size   = config["data"]["validation_size"]
        self.rng        = config["data"]["random_state"]

    def split(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple:
        # First: peel off test set
        X_tv, X_test, y_tv, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            stratify=y,
            random_state=self.rng,
        )
        # Second: split remaining into train + val
        val_ratio = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv,
            test_size=val_ratio,
            stratify=y_tv,
            random_state=self.rng,
        )

        log.info("Split sizes → train: %d | val: %d | test: %d",
                 len(y_train), len(y_val), len(y_test))
        log.info("Churn rate  → train: %.2f | val: %.2f | test: %.2f",
                 y_train.mean(), y_val.mean(), y_test.mean())

        return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────
# EDA Report
# ─────────────────────────────────────────────────────────

def generate_eda_report(df: pd.DataFrame, output_dir: str = "data") -> None:
    """Save key EDA statistics to CSV files."""
    out = Path(output_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    # Numerical summary
    df.describe().T.to_csv(out / "numerical_summary.csv")

    # Churn by categorical columns
    cat_cols = df.select_dtypes(include=object).columns
    records  = []
    for col in cat_cols:
        ct = df.groupby(col)["Churn"].agg(["mean", "count"]).reset_index()
        ct.columns = ["value", "churn_rate", "count"]
        ct.insert(0, "feature", col)
        records.append(ct)

    if records:
        pd.concat(records, ignore_index=True).to_csv(
            out / "churn_by_category.csv", index=False
        )

    # Correlation matrix for numerical features
    df.select_dtypes(include=np.number).corr().to_csv(
        out / "correlation_matrix.csv"
    )

    log.info("EDA report saved → %s", out)


# ─────────────────────────────────────────────────────────
# End-to-end convenience function
# ─────────────────────────────────────────────────────────

def run_preprocessing(
    config_path: str = "config/config.yaml",
) -> Tuple:
    """Load → validate → engineer → preprocess → split.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor
    """
    cfg = load_config(config_path)

    loader      = DataLoader(cfg)
    preprocessor = ChurnPreprocessor(cfg)
    splitter    = DataSplitter(cfg)

    df  = loader.load()
    df  = loader.validate(df)
    loader.summary(df)
    generate_eda_report(df)

    X, y = preprocessor.fit_transform(df)

    # Save fitted preprocessor
    prep_path = (
        Path(cfg["model_registry"]["models_dir"]) /
        cfg["model_registry"]["preprocessor_name"]
    )
    preprocessor.save(str(prep_path))

    splits = splitter.split(X, y)
    return (*splits, preprocessor)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(message)s")
    run_preprocessing()
