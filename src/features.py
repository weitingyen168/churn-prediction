"""Feature engineering: derived features and column-group definitions.

All functions are pure -- they take a DataFrame and return a new one, leaving
the input untouched -- so they are trivially unit-testable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Raw categorical columns that get one-hot encoded downstream.
BASE_CATEGORICAL = ["contract_type", "payment_method", "internet_type"]

# Raw numeric columns present in the source data.
BASE_NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "avg_monthly_gb",
    "login_frequency",
    "num_addon_services",
    "is_senior",
    "paperless_billing",
]

# Derived numeric columns added by :func:`add_derived_features`.
DERIVED_NUMERIC = [
    "avg_charges_per_month",
    "tickets_per_tenure",
    "is_new_customer",
    "high_value",
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered features appended.

    Derived features
    ----------------
    avg_charges_per_month : total spend normalized by tenure (guards div-by-0)
    tickets_per_tenure    : support burden relative to how long they've stayed
    is_new_customer       : tenure below 6 months (early-churn risk window)
    high_value            : monthly charge in the top quartile
    """
    out = df.copy()

    tenure_safe = out["tenure_months"].clip(lower=1)
    out["avg_charges_per_month"] = (out["total_charges"] / tenure_safe).round(2)
    out["tickets_per_tenure"] = (out["num_support_tickets"] / tenure_safe).round(4)
    out["is_new_customer"] = (out["tenure_months"] < 6).astype(int)

    threshold = out["monthly_charges"].quantile(0.75)
    out["high_value"] = (out["monthly_charges"] >= threshold).astype(int)

    return out


def feature_columns() -> dict[str, list[str]]:
    """Return the numeric / categorical column groups after engineering."""
    return {
        "numeric": BASE_NUMERIC + DERIVED_NUMERIC,
        "categorical": BASE_CATEGORICAL,
    }


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature-engineering entry point used by the model pipeline."""
    return add_derived_features(df)
