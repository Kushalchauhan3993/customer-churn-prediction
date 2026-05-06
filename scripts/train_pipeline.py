"""
scripts/train_pipeline.py
==========================
End-to-end training pipeline:
  generate data → preprocess → train → evaluate → save

Run from project root:
    python scripts/train_pipeline.py
"""

import logging
import sys
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from scripts.generate_data import main as generate_data
from src.data_preprocessing import run_preprocessing
from src.model_training import run_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

CONFIG_PATH = "config/config.yaml"


def main():
    log.info("=" * 60)
    log.info("  CUSTOMER CHURN ML — TRAINING PIPELINE")
    log.info("=" * 60)

    # ── Step 1: Generate / load data ─────────────────────
    log.info("\n[STEP 1/3] Data preparation …")
    raw_path = Path("data/raw/customer_data.csv")
    if not raw_path.exists():
        log.info("Raw data not found — generating synthetic dataset …")
        generate_data()
    else:
        log.info("Using existing dataset: %s", raw_path)

    # ── Step 2: Preprocess ────────────────────────────────
    log.info("\n[STEP 2/3] Preprocessing & feature engineering …")
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = \
        run_preprocessing(CONFIG_PATH)

    feature_names = preprocessor.feature_names_
    log.info("Feature matrix shape: %s", X_train.shape)

    # ── Step 3: Train & evaluate ─────────────────────────
    log.info("\n[STEP 3/3] Training & evaluating models …")
    best_model, results, fi_df = run_training(
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        feature_names,
        config_path=CONFIG_PATH,
    )

    # ── Summary ───────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  PIPELINE COMPLETE ✅")
    log.info("=" * 60)
    log.info("Best model saved to: models/best_model.pkl")
    log.info("Preprocessor saved : models/preprocessor.pkl")
    log.info("Top 5 features:")
    for _, row in fi_df.head(5).iterrows():
        log.info("  #%-2d %-35s %.4f", row["rank"], row["feature"], row["importance"])
    log.info("=" * 60)


if __name__ == "__main__":
    main()
