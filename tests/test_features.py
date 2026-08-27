"""Feature engineering must be pure and produce the expected derived columns."""
import pandas as pd

from src.features import (
    DERIVED_NUMERIC,
    add_derived_features,
    engineer,
    feature_columns,
)


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure_months": [0, 12, 48],
            "monthly_charges": [20.0, 70.0, 120.0],
            "total_charges": [0.0, 840.0, 5760.0],
            "num_support_tickets": [0, 3, 1],
            "avg_monthly_gb": [10.0, 200.0, 400.0],
            "login_frequency": [5, 20, 40],
            "num_addon_services": [0, 2, 5],
            "is_senior": [0, 1, 0],
            "paperless_billing": [1, 0, 1],
            "contract_type": ["month-to-month", "one-year", "two-year"],
            "payment_method": ["electronic check", "credit card", "bank transfer"],
            "internet_type": ["fiber", "dsl", "fiber"],
        }
    )


def test_add_derived_features_is_pure():
    df = _tiny_frame()
    before = df.copy(deep=True)
    _ = add_derived_features(df)
    pd.testing.assert_frame_equal(df, before)  # input untouched


def test_derived_columns_present_and_shaped():
    out = add_derived_features(_tiny_frame())
    for col in DERIVED_NUMERIC:
        assert col in out.columns
    assert len(out) == 3
    # Original rows preserved, only columns added.
    assert out.shape[1] == _tiny_frame().shape[1] + len(DERIVED_NUMERIC)


def test_derived_values_are_correct():
    out = add_derived_features(_tiny_frame())
    # tenure clipped at 1 for the zero-tenure row -> avg == total_charges.
    assert out.loc[0, "avg_charges_per_month"] == 0.0
    assert out.loc[1, "avg_charges_per_month"] == 70.0
    assert out.loc[0, "is_new_customer"] == 1   # tenure 0 < 6
    assert out.loc[2, "is_new_customer"] == 0   # tenure 48
    assert out.loc[2, "high_value"] == 1        # top charge


def test_feature_columns_partition_matches_engineered_frame():
    out = engineer(_tiny_frame())
    cols = feature_columns()
    for c in cols["numeric"] + cols["categorical"]:
        assert c in out.columns
