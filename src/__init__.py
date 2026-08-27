"""Reusable, testable churn-prediction components.

Modules:
    data      -- load the customer dataset
    features  -- feature engineering (derived features + column groups)
    model     -- scikit-learn training pipeline and baseline
    evaluate  -- metric helpers (ROC AUC, PR AUC, confusion matrix, report)
"""

__all__ = ["data", "features", "model", "evaluate"]
