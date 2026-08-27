"""Model training: a scikit-learn pipeline plus a majority-class baseline."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import engineer, feature_columns

RANDOM_STATE = 42
TEST_SIZE = 0.25


@dataclass
class Dataset:
    """A reproducible train/test split of engineered features."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def make_split(X: pd.DataFrame, y: pd.Series) -> Dataset:
    """Engineer features then produce a fixed, stratified train/test split."""
    X_eng = engineer(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_eng,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return Dataset(X_train, X_test, y_train, y_test)


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categoricals."""
    cols = feature_columns()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cols["numeric"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                cols["categorical"],
            ),
        ]
    )


def build_model() -> Pipeline:
    """Full preprocessing + GradientBoosting classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                GradientBoostingClassifier(random_state=RANDOM_STATE),
            ),
        ]
    )


def build_baseline() -> DummyClassifier:
    """Majority-class baseline for an honest comparison."""
    return DummyClassifier(strategy="most_frequent")


def train(X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, DummyClassifier, Dataset]:
    """Fit the model and baseline on a shared split; return both + the split."""
    data = make_split(X, y)
    model = build_model().fit(data.X_train, data.y_train)
    baseline = build_baseline().fit(data.X_train, data.y_train)
    return model, baseline, data
