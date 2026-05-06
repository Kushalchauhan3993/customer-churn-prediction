"""
src/model_training.py
=====================
Model training, hyperparameter tuning, evaluation, and persistence
for the Customer Churn Prediction system.

Algorithms implemented
----------------------
1. Logistic Regression  (interpretable baseline)
2. Random Forest        (ensemble, handles non-linearity)
3. XGBoost              (gradient boosted trees, top performer)
4. Gradient Boosting    (sklearn native GB for comparison)

Evaluation metrics
------------------
* Accuracy
* Precision, Recall, F1-Score (class-weighted)
* ROC-AUC
* Average Precision (PR-AUC)
* Confusion Matrix
* Cross-validation scores (5-fold, stratified)
"""

from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────

def build_models(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Instantiate all models from config."""
    mc = cfg["models"]
    return {
        "Logistic Regression": LogisticRegression(
            C=mc["logistic_regression"]["C"],
            max_iter=mc["logistic_regression"]["max_iter"],
            solver=mc["logistic_regression"]["solver"],
            class_weight=mc["logistic_regression"]["class_weight"],
            random_state=cfg["data"]["random_state"],
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=mc["random_forest"]["n_estimators"],
            max_depth=mc["random_forest"]["max_depth"],
            min_samples_split=mc["random_forest"]["min_samples_split"],
            min_samples_leaf=mc["random_forest"]["min_samples_leaf"],
            class_weight=mc["random_forest"]["class_weight"],
            random_state=mc["random_forest"]["random_state"],
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=mc["xgboost"]["n_estimators"],
            max_depth=mc["xgboost"]["max_depth"],
            learning_rate=mc["xgboost"]["learning_rate"],
            subsample=mc["xgboost"]["subsample"],
            colsample_bytree=mc["xgboost"]["colsample_bytree"],
            scale_pos_weight=mc["xgboost"]["scale_pos_weight"],
            random_state=mc["xgboost"]["random_state"],
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=mc["gradient_boosting"]["n_estimators"],
            max_depth=mc["gradient_boosting"]["max_depth"],
            learning_rate=mc["gradient_boosting"]["learning_rate"],
            subsample=mc["gradient_boosting"]["subsample"],
            random_state=mc["gradient_boosting"]["random_state"],
        ),
    }


# ─────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────

class ModelEvaluator:
    """Compute and display a full suite of evaluation metrics."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        split_name: str = "Test",
    ) -> Dict[str, float]:
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = (y_prob >= self.threshold).astype(int)

        metrics = {
            "accuracy":          round(accuracy_score(y, y_pred), 4),
            "precision":         round(precision_score(y, y_pred, zero_division=0), 4),
            "recall":            round(recall_score(y, y_pred, zero_division=0), 4),
            "f1_score":          round(f1_score(y, y_pred, zero_division=0), 4),
            "roc_auc":           round(roc_auc_score(y, y_prob), 4),
            "pr_auc":            round(average_precision_score(y, y_prob), 4),
            "confusion_matrix":  confusion_matrix(y, y_pred).tolist(),
        }

        log.info(
            "[%s] Acc=%.4f | F1=%.4f | AUC=%.4f | PR-AUC=%.4f",
            split_name,
            metrics["accuracy"],
            metrics["f1_score"],
            metrics["roc_auc"],
            metrics["pr_auc"],
        )
        return metrics

    def cross_validate_model(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
    ) -> Dict[str, float]:
        cv_results = cross_validate(
            model, X, y,
            cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
            scoring=["roc_auc", "f1", "accuracy"],
            n_jobs=-1,
            return_train_score=True,
        )
        summary = {
            "cv_roc_auc_mean":  round(cv_results["test_roc_auc"].mean(), 4),
            "cv_roc_auc_std":   round(cv_results["test_roc_auc"].std(), 4),
            "cv_f1_mean":       round(cv_results["test_f1"].mean(), 4),
            "cv_accuracy_mean": round(cv_results["test_accuracy"].mean(), 4),
            "cv_train_auc_mean":round(cv_results["train_roc_auc"].mean(), 4),
        }
        return summary

    def print_report(
        self,
        model_name: str,
        metrics: Dict[str, float],
        cv_metrics: Optional[Dict] = None,
    ) -> None:
        sep = "═" * 60
        print(f"\n{sep}")
        print(f"  {model_name.upper()}")
        print(sep)
        print(f"  Accuracy   : {metrics['accuracy']:.4f}")
        print(f"  Precision  : {metrics['precision']:.4f}")
        print(f"  Recall     : {metrics['recall']:.4f}")
        print(f"  F1-Score   : {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC     : {metrics['pr_auc']:.4f}")
        if cv_metrics:
            print(f"\n  CV AUC     : {cv_metrics['cv_roc_auc_mean']:.4f}"
                  f" ± {cv_metrics['cv_roc_auc_std']:.4f}")
            print(f"  CV F1      : {cv_metrics['cv_f1_mean']:.4f}")
        cm = np.array(metrics["confusion_matrix"])
        print(f"\n  Confusion Matrix:")
        print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
        print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")
        print(sep)


# ─────────────────────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────────────────────

class FeatureImportanceAnalyzer:
    """Extract & rank feature importances from any trained model."""

    def get_importances(
        self,
        model,
        feature_names: List[str],
        top_n: int = 20,
    ) -> pd.DataFrame:
        importances = None

        # Tree-based models
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_

        # Logistic Regression → use |coefficient|
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])

        if importances is None:
            log.warning("Model has no feature importance attribute.")
            return pd.DataFrame()

        df = pd.DataFrame({
            "feature":    feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        df["rank"]             = range(1, len(df) + 1)
        df["importance_pct"]   = (df["importance"] / df["importance"].sum() * 100).round(2)
        df["cumulative_pct"]   = df["importance_pct"].cumsum().round(2)

        log.info("Top %d features (cover %.1f%% importance):",
                 top_n, df.head(top_n)["importance_pct"].sum())
        for _, row in df.head(10).iterrows():
            log.info("  #%-2d %-40s %.4f (%.1f%%)",
                     row["rank"], row["feature"],
                     row["importance"], row["importance_pct"])

        return df.head(top_n)


# ─────────────────────────────────────────────────────────
# Hyperparameter Tuner
# ─────────────────────────────────────────────────────────

class HyperparameterTuner:
    """RandomizedSearchCV wrapper for best model refinement."""

    PARAM_GRIDS = {
        "XGBoost": {
            "n_estimators":    [100, 200, 300],
            "max_depth":       [4, 6, 8],
            "learning_rate":   [0.01, 0.05, 0.1],
            "subsample":       [0.7, 0.8, 0.9],
            "colsample_bytree":[0.7, 0.8, 0.9],
            "scale_pos_weight":[2, 3, 4],
        },
        "Random Forest": {
            "n_estimators":    [100, 200, 300],
            "max_depth":       [8, 10, 15, None],
            "min_samples_split":[2, 5, 10],
            "min_samples_leaf":[1, 2, 4],
        },
        "Logistic Regression": {
            "C":     [0.001, 0.01, 0.1, 1, 10, 100],
            "solver":["lbfgs", "saga"],
        },
    }

    def __init__(self, config: Dict[str, Any]):
        self.n_iter  = config["tuning"]["n_iter"]
        self.cv      = config["tuning"]["cv_folds"]
        self.scoring = config["tuning"]["scoring"]
        self.rng     = config["data"]["random_state"]

    def tune(
        self,
        model_name: str,
        model,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ):
        param_grid = self.PARAM_GRIDS.get(model_name)
        if param_grid is None:
            log.info("No tuning grid for %s — skipping.", model_name)
            return model

        log.info("Hyperparameter tuning: %s (%d iterations, %d-fold CV) …",
                 model_name, self.n_iter, self.cv)

        search = RandomizedSearchCV(
            model,
            param_distributions=param_grid,
            n_iter=self.n_iter,
            cv=StratifiedKFold(n_splits=self.cv, shuffle=True,
                               random_state=self.rng),
            scoring=self.scoring,
            n_jobs=-1,
            random_state=self.rng,
            verbose=0,
        )
        search.fit(X_train, y_train)
        log.info("Best %s score: %.4f", self.scoring, search.best_score_)
        log.info("Best params: %s", search.best_params_)
        return search.best_estimator_


# ─────────────────────────────────────────────────────────
# Model Registry / Persistence
# ─────────────────────────────────────────────────────────

class ModelRegistry:
    """Save, load, and version ML models with metadata."""

    def __init__(self, config: Dict[str, Any]):
        self.models_dir  = Path(config["model_registry"]["models_dir"])
        self.best_name   = config["model_registry"]["best_model_name"]
        self.meta_name   = config["model_registry"]["metadata_name"]
        self.ver_prefix  = config["model_registry"]["version_prefix"]
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _version_tag(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_model(
        self,
        model,
        model_name: str,
        metrics: Dict,
        is_best: bool = False,
    ) -> str:
        tag   = self._version_tag()
        fname = f"{model_name.replace(' ', '_')}_{tag}.pkl"
        path  = self.models_dir / fname
        joblib.dump(model, path)
        log.info("Saved %s → %s", model_name, path)

        if is_best:
            best_path = self.models_dir / self.best_name
            joblib.dump(model, best_path)
            log.info("⭐  Updated best model → %s", best_path)

        return str(path)

    def save_metadata(
        self,
        results: Dict[str, Any],
        best_model_name: str,
        feature_names: List[str],
    ) -> None:
        meta = {
            "trained_at":      datetime.now().isoformat(),
            "best_model":      best_model_name,
            "feature_count":   len(feature_names),
            "feature_names":   feature_names[:30],   # truncate for JSON size
            "model_results":   {
                name: {k: v for k, v in res.items() if k != "confusion_matrix"}
                for name, res in results.items()
            },
        }
        path = self.models_dir / self.meta_name
        with open(path, "w") as f:
            json.dump(meta, f, indent=2)
        log.info("Metadata saved → %s", path)

    def load_best_model(self):
        path = self.models_dir / self.best_name
        if not path.exists():
            raise FileNotFoundError(f"Best model not found at {path}")
        model = joblib.load(path)
        log.info("Loaded best model ← %s", path)
        return model

    def load_metadata(self) -> Dict:
        path = self.models_dir / self.meta_name
        with open(path) as f:
            return json.load(f)


# ─────────────────────────────────────────────────────────
# Trainer (orchestrates everything)
# ─────────────────────────────────────────────────────────

class ChurnModelTrainer:
    """
    High-level orchestrator:
      build → train → evaluate → tune best → save
    """

    def __init__(self, config: Dict[str, Any]):
        self.config    = config
        self.evaluator = ModelEvaluator(
            threshold=config["evaluation"]["classification_threshold"]
        )
        self.fi_analyzer = FeatureImportanceAnalyzer()
        self.registry    = ModelRegistry(config)
        self.tuner       = HyperparameterTuner(config)

    def train_all(
        self,
        X_train: np.ndarray,
        X_val:   np.ndarray,
        X_test:  np.ndarray,
        y_train: np.ndarray,
        y_val:   np.ndarray,
        y_test:  np.ndarray,
        feature_names: List[str],
        tune_best: bool = True,
    ) -> Tuple[Any, Dict[str, Dict], pd.DataFrame]:
        """
        Train, evaluate, and optionally tune all models.

        Returns
        -------
        best_model        : the best fitted estimator
        all_results       : dict of name → metric dict
        feature_importance: DataFrame of the best model's feature importances
        """
        models     = build_models(self.config)
        all_results: Dict[str, Dict] = {}
        best_auc   = -np.inf
        best_model = None
        best_name  = ""

        print("\n" + "█" * 60)
        print("  TRAINING ALL MODELS")
        print("█" * 60)

        for name, model in models.items():
            log.info("\n▶  Training: %s", name)

            # Fit on training data
            model.fit(X_train, y_train)

            # Evaluate on val set (for model selection)
            val_metrics = self.evaluator.evaluate(model, X_val, y_val, "Val")
            cv_metrics  = self.evaluator.cross_validate_model(
                model, X_train, y_train
            )

            self.evaluator.print_report(name, val_metrics, cv_metrics)

            all_results[name] = {
                **val_metrics,
                **cv_metrics,
                "model_name": name,
            }

            # Track best by ROC-AUC
            if val_metrics["roc_auc"] > best_auc:
                best_auc   = val_metrics["roc_auc"]
                best_model = model
                best_name  = name

        # ── Tune the best model ──────────────────────────
        if tune_best:
            log.info("\n🔧  Tuning best model: %s", best_name)
            best_model = self.tuner.tune(
                best_name, best_model, X_train, y_train
            )
            best_model.fit(X_train, y_train)

        # ── Final evaluation on held-out test set ────────
        print("\n" + "█" * 60)
        print("  FINAL TEST EVALUATION — " + best_name.upper())
        print("█" * 60)
        test_metrics = self.evaluator.evaluate(
            best_model, X_test, y_test, "Test"
        )
        self.evaluator.print_report(
            f"{best_name} [FINAL TEST]", test_metrics
        )
        all_results[best_name]["test_metrics"] = test_metrics

        # ── Feature importance ───────────────────────────
        fi_df = self.fi_analyzer.get_importances(best_model, feature_names)

        # ── Persist ──────────────────────────────────────
        for name, model in models.items():
            is_best = (name == best_name)
            self.registry.save_model(
                model if not is_best else best_model,
                name, all_results[name], is_best=is_best
            )

        self.registry.save_metadata(all_results, best_name, feature_names)

        # ── Save feature importance CSV ───────────────────
        fi_path = Path(self.config["model_registry"]["models_dir"]) / \
                  "feature_importance.csv"
        fi_df.to_csv(fi_path, index=False)
        log.info("Feature importance saved → %s", fi_path)

        return best_model, all_results, fi_df

    def compare_models(self, all_results: Dict[str, Dict]) -> pd.DataFrame:
        """Return a tidy comparison DataFrame."""
        rows = []
        for name, res in all_results.items():
            rows.append({
                "Model":       name,
                "Accuracy":    res.get("accuracy",  "-"),
                "Precision":   res.get("precision", "-"),
                "Recall":      res.get("recall",    "-"),
                "F1":          res.get("f1_score",  "-"),
                "ROC-AUC":     res.get("roc_auc",   "-"),
                "PR-AUC":      res.get("pr_auc",    "-"),
                "CV AUC Mean": res.get("cv_roc_auc_mean", "-"),
                "CV AUC Std":  res.get("cv_roc_auc_std",  "-"),
            })
        df = pd.DataFrame(rows).set_index("Model")
        print("\n" + "═" * 80)
        print("  MODEL COMPARISON TABLE")
        print("═" * 80)
        print(df.to_string())
        print("═" * 80 + "\n")
        return df


# ─────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────

def run_training(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    feature_names: List[str],
    config_path: str = "config/config.yaml",
):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    trainer = ChurnModelTrainer(cfg)
    best_model, results, fi_df = trainer.train_all(
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        feature_names,
        tune_best=True,
    )
    trainer.compare_models(results)
    return best_model, results, fi_df
