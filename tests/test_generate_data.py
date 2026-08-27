"""The synthetic generator must be deterministic and well-formed."""
import importlib.util
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# Load data/generate_data.py as a module (it lives outside the src package).
_spec = importlib.util.spec_from_file_location(
    "generate_data", REPO_ROOT / "data" / "generate_data.py"
)
generate_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate_data)


def test_same_seed_is_reproducible():
    a = generate_data.generate(seed=7, rows=500)
    b = generate_data.generate(seed=7, rows=500)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_data():
    a = generate_data.generate(seed=7, rows=500)
    b = generate_data.generate(seed=8, rows=500)
    assert not a.equals(b)


def test_shape_and_columns():
    df = generate_data.generate(seed=7, rows=500)
    assert len(df) == 500
    expected = {
        "customer_id",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "contract_type",
        "payment_method",
        "internet_type",
        "num_support_tickets",
        "avg_monthly_gb",
        "login_frequency",
        "num_addon_services",
        "is_senior",
        "paperless_billing",
        "churn",
    }
    assert expected.issubset(set(df.columns))


def test_label_is_binary_with_signal():
    df = generate_data.generate(seed=7, rows=2000)
    assert set(df["churn"].unique()) <= {0, 1}
    # Not degenerate: churn should be a realistic minority-ish rate.
    rate = df["churn"].mean()
    assert 0.15 < rate < 0.45


def test_ranges_are_sane():
    df = generate_data.generate(seed=7, rows=2000)
    assert df["tenure_months"].between(0, 72).all()
    assert (df["monthly_charges"] > 0).all()
    assert (df["total_charges"] >= 0).all()
    assert (df["num_support_tickets"] >= 0).all()


def test_month_to_month_churns_more_than_two_year():
    # Sanity check the baked-in signal: flexible contracts churn more.
    df = generate_data.generate(seed=7, rows=5000)
    m2m = df.loc[df["contract_type"] == "month-to-month", "churn"].mean()
    two_year = df.loc[df["contract_type"] == "two-year", "churn"].mean()
    assert m2m > two_year
