"""Data loading helpers for the churn dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Repo root = parent of the src/ package.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "customers.csv"

TARGET = "churn"
ID_COLUMN = "customer_id"


def load_customers(path: str | Path | None = None) -> pd.DataFrame:
    """Load the customer dataset as a DataFrame.

    Parameters
    ----------
    path:
        Optional path to a CSV. Defaults to ``data/customers.csv`` at the repo
        root so callers (notebook, tests, CLI) all resolve the same file.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Run `python data/generate_data.py` first."
        )
    return pd.read_csv(csv_path)


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a loaded frame into feature matrix X and target y.

    The customer id is dropped from features (it carries no signal).
    """
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    return X, y
