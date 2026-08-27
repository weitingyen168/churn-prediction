"""Deterministic synthetic customer dataset generator for churn-prediction.

Generates a realistic SaaS/telecom customer table (~5000 rows) with a churn
label that genuinely *depends* on the features (contract type, tenure, price,
support load, engagement) plus an unobserved noise term -- so a well-tuned
model lands around 0.80-0.88 ROC AUC rather than a suspicious 1.0.

    python data/generate_data.py                 # writes data/customers.csv
    python data/generate_data.py --out other.csv --seed 42 --rows 5000

The generator is fully offline and deterministic for a given seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]
CONTRACT_PROBS = [0.55, 0.25, 0.20]

PAYMENT_METHODS = ["electronic check", "mailed check", "bank transfer", "credit card"]
PAYMENT_PROBS = [0.35, 0.20, 0.22, 0.23]

INTERNET_TYPES = ["fiber", "dsl", "none"]
INTERNET_PROBS = [0.45, 0.40, 0.15]

DEFAULT_ROWS = 5000
DEFAULT_SEED = 7


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(seed: int = DEFAULT_SEED, rows: int = DEFAULT_ROWS) -> pd.DataFrame:
    """Build a synthetic customer DataFrame with a signal-bearing churn label."""
    rng = np.random.default_rng(seed)

    # --- customer identifiers -------------------------------------------------
    customer_id = np.array([f"C{100000 + i}" for i in range(rows)])

    # --- categorical attributes ----------------------------------------------
    contract_type = rng.choice(CONTRACT_TYPES, size=rows, p=CONTRACT_PROBS)
    payment_method = rng.choice(PAYMENT_METHODS, size=rows, p=PAYMENT_PROBS)
    internet_type = rng.choice(INTERNET_TYPES, size=rows, p=INTERNET_PROBS)

    # Longer contracts skew toward longer tenures.
    tenure_base = rng.gamma(shape=2.0, scale=9.0, size=rows)
    contract_bonus = np.where(
        contract_type == "two-year", 22.0,
        np.where(contract_type == "one-year", 11.0, 0.0),
    )
    tenure_months = np.clip(tenure_base + contract_bonus, 0, 72).round().astype(int)

    # --- charges --------------------------------------------------------------
    monthly_charges = np.clip(rng.normal(70, 25, size=rows), 18, 130).round(2)
    # Total charges roughly tenure * monthly with slack for plan changes.
    noise = rng.normal(1.0, 0.05, size=rows)
    total_charges = np.clip(
        tenure_months * monthly_charges * noise, 0, None
    ).round(2)

    # --- support & engagement -------------------------------------------------
    num_support_tickets = rng.poisson(1.6, size=rows).astype(int)
    # Monthly data usage in GB; fiber users use more.
    usage_base = np.where(internet_type == "fiber", 340, np.where(internet_type == "dsl", 160, 40))
    avg_monthly_gb = np.clip(rng.normal(usage_base, 60, size=rows), 0, None).round(1)
    # Logins per month; engagement signal, correlated with tenure.
    login_frequency = np.clip(
        rng.normal(18, 7, size=rows) + tenure_months * 0.05, 0, None
    ).round().astype(int)
    num_addon_services = rng.integers(0, 6, size=rows)
    is_senior = rng.binomial(1, 0.16, size=rows)
    paperless_billing = rng.binomial(1, 0.6, size=rows)

    # --- latent churn logit ---------------------------------------------------
    # Standardize the numeric drivers so coefficients are interpretable.
    def z(a: np.ndarray) -> np.ndarray:
        return (a - a.mean()) / (a.std() + 1e-9)

    logit = (
        -2.55  # intercept -> base churn rate around 27%
        + np.where(contract_type == "month-to-month", 1.55, 0.0)
        + np.where(contract_type == "two-year", -1.05, 0.0)
        + np.where(payment_method == "electronic check", 0.75, 0.0)
        + 0.60 * z(num_support_tickets)
        + 0.95 * z(np.maximum(24 - tenure_months, 0))   # short tenure -> churn
        + 0.50 * z(monthly_charges)
        - 0.55 * z(login_frequency)                     # engaged users stay
        - 0.28 * z(num_addon_services)
        + 0.22 * is_senior
        + 0.15 * paperless_billing
    )

    # Unobserved noise: caps achievable AUC in the target 0.80-0.88 band.
    logit = logit + rng.normal(0, 1.0, size=rows)

    churn_prob = _sigmoid(logit)
    churn = rng.binomial(1, churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_type": internet_type,
            "num_support_tickets": num_support_tickets,
            "avg_monthly_gb": avg_monthly_gb,
            "login_frequency": login_frequency,
            "num_addon_services": num_addon_services,
            "is_senior": is_senior,
            "paperless_billing": paperless_billing,
            "churn": churn,
        }
    )
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic churn dataset.")
    default_out = Path(__file__).resolve().parent / "customers.csv"
    parser.add_argument("--out", "-o", default=str(default_out))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    args = parser.parse_args(argv)

    df = generate(seed=args.seed, rows=args.rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"wrote {len(df)} rows to {out_path} (churn rate {df['churn'].mean():.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
