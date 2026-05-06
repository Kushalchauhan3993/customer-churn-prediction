"""
generate_data.py
================
Generates a realistic synthetic customer churn dataset that mirrors
the structure of the well-known IBM Telco Customer Churn dataset.

Run:
    python scripts/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────
RANDOM_STATE = 42
N_CUSTOMERS   = 7_043          # matches Telco dataset size
OUTPUT_PATH   = Path("data/raw/customer_data.csv")

rng = np.random.default_rng(RANDOM_STATE)


def _choice(options, weights, size):
    """Weighted categorical choice using rng."""
    probs = np.array(weights, dtype=float)
    probs /= probs.sum()
    return rng.choice(options, size=size, p=probs)


def generate_dataset(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """Return a synthetic Telco-style churn DataFrame."""

    # ── Demographics ──────────────────────────────────────
    gender         = _choice(["Male", "Female"], [1, 1], n)
    senior_citizen = _choice([0, 1], [4, 1], n)
    partner        = _choice(["Yes", "No"], [1, 1], n)
    dependents     = _choice(["Yes", "No"], [3, 7], n)

    # ── Tenure (months) — mixture model for realism ───────
    tenure_short  = rng.integers(1, 13,  size=n)
    tenure_long   = rng.integers(12, 72, size=n)
    is_long       = rng.random(n) > 0.55
    tenure        = np.where(is_long, tenure_long, tenure_short)

    # ── Phone & Internet Services ─────────────────────────
    phone_service    = _choice(["Yes", "No"], [9, 1], n)
    multiple_lines   = np.where(
        phone_service == "No", "No phone service",
        _choice(["Yes", "No"], [1, 1], n)
    )

    internet_service = _choice(["DSL", "Fiber optic", "No"], [3, 4, 3], n)

    def internet_addon(on_if_internet: list, off_label="No internet service"):
        return np.where(
            internet_service == "No", off_label,
            _choice(on_if_internet, [1, 1], n)
        )

    online_security  = internet_addon(["Yes", "No"])
    online_backup    = internet_addon(["Yes", "No"])
    device_protect   = internet_addon(["Yes", "No"])
    tech_support     = internet_addon(["Yes", "No"])
    streaming_tv     = internet_addon(["Yes", "No"])
    streaming_movies = internet_addon(["Yes", "No"])

    # ── Contract & Billing ────────────────────────────────
    contract         = _choice(["Month-to-month", "One year", "Two year"],
                                [5, 2, 3], n)
    paperless        = _choice(["Yes", "No"], [6, 4], n)
    payment_method   = _choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        [3, 2, 2, 3], n
    )

    # ── Charges ───────────────────────────────────────────
    base_charge = rng.uniform(18, 30, n)
    fiber_bonus = np.where(internet_service == "Fiber optic", 30, 0)
    dsl_bonus   = np.where(internet_service == "DSL", 15, 0)

    addon_count = (
        (online_security  == "Yes").astype(int) +
        (online_backup    == "Yes").astype(int) +
        (device_protect   == "Yes").astype(int) +
        (tech_support     == "Yes").astype(int) +
        (streaming_tv     == "Yes").astype(int) +
        (streaming_movies == "Yes").astype(int)
    )

    monthly_charges = (
        base_charge + fiber_bonus + dsl_bonus +
        addon_count * rng.uniform(4, 9, n) +
        rng.normal(0, 2, n)
    ).clip(18, 120).round(2)

    total_charges   = (monthly_charges * tenure + rng.normal(0, 20, n)).clip(18).round(2)

    # ── Churn Label (realistic, imbalanced ~26 %) ────────
    # Churn probability driven by business-logic factors
    churn_prob = (
        0.05                                                         # base
        + 0.35 * (contract == "Month-to-month")
        - 0.20 * (contract == "Two year")
        + 0.20 * (tenure < 6)
        - 0.15 * (tenure > 48)
        + 0.15 * (internet_service == "Fiber optic")
        + 0.10 * (online_security == "No")
        + 0.10 * (tech_support == "No")
        + 0.08 * (payment_method == "Electronic check")
        + 0.05 * (monthly_charges > 80)
        - 0.10 * (partner == "Yes")
        + rng.normal(0, 0.05, n)
    ).clip(0, 1)

    churn = (rng.random(n) < churn_prob).astype(int)

    # ── Assemble DataFrame ────────────────────────────────
    customer_ids = [f"CUST-{str(i).zfill(6)}" for i in range(1, n + 1)]

    df = pd.DataFrame({
        "customerID":       customer_ids,
        "gender":           gender,
        "SeniorCitizen":    senior_citizen,
        "Partner":          partner,
        "Dependents":       dependents,
        "tenure":           tenure,
        "PhoneService":     phone_service,
        "MultipleLines":    multiple_lines,
        "InternetService":  internet_service,
        "OnlineSecurity":   online_security,
        "OnlineBackup":     online_backup,
        "DeviceProtection": device_protect,
        "TechSupport":      tech_support,
        "StreamingTV":      streaming_tv,
        "StreamingMovies":  streaming_movies,
        "Contract":         contract,
        "PaperlessBilling": paperless,
        "PaymentMethod":    payment_method,
        "MonthlyCharges":   monthly_charges,
        "TotalCharges":     total_charges,
        "Churn":            churn,
    })

    churn_rate = df["Churn"].mean()
    log.info("Generated %d customers | Churn rate: %.1f%%", n, churn_rate * 100)
    return df


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_PATH, index=False)
    log.info("Dataset saved → %s", OUTPUT_PATH)
    log.info("Shape: %s", df.shape)
    log.info("\n%s", df.head(3).to_string())


if __name__ == "__main__":
    main()
